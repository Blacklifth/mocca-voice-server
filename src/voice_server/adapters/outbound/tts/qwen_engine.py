"""Adaptador de salida para Qwen3-TTS acelerado con CUDA Graphs (`FasterQwen3TTS`) + fallback CPU."""

from __future__ import annotations

import gc
import importlib.util
import inspect
import logging
import os
from dataclasses import dataclass
from typing import Any

import numpy as np

from voice_server.domain.exceptions import EngineExecutionError
from voice_server.domain.models import (
    SUPPORTED_LANGUAGES,
    EngineStatus,
    GenerationParams,
    RawWaveform,
    RuntimeSettings,
    VoiceProfile,
)

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

logger = logging.getLogger(__name__)


@dataclass
class _CachedVoicePrompt:
    mtime_ns: int
    x_vector_only_mode: bool
    prompt: Any


class QwenTtsAdapter:
    """Implementa `TtsEnginePort` usando `FasterQwen3TTS` (CUDA Graphs, 6-10x más rápido) en GPU."""

    def __init__(self, initial_settings: RuntimeSettings | None = None) -> None:
        self._settings = initial_settings or RuntimeSettings()
        self._model: Any = None
        self._using_cuda_graphs: bool = False
        self._prompt_cache: dict[str, _CachedVoicePrompt] = {}
        self._voice_mtimes: dict[str, int] = {}
        self._supported_languages: tuple[str, ...] = SUPPORTED_LANGUAGES

    def _resolve_torch_dtype(self, torch_mod: Any, dtype_name: str) -> Any:
        mapping = {
            "bfloat16": torch_mod.bfloat16,
            "float16": torch_mod.float16,
            "float32": torch_mod.float32,
        }
        return mapping.get(dtype_name, torch_mod.bfloat16)

    def _resolve_attn_impl(self, requested: str, device: str) -> str:
        if device.startswith("cpu"):
            return "eager"
        if requested == "flash_attention_2" and importlib.util.find_spec("flash_attn") is None:
            logger.info(
                "flash_attn no instalado en Windows; usando kernels nativos 'sdpa' + CUDA Graphs."
            )
            return "sdpa"
        return requested

    def _enable_cuda_fast_flags(self, torch_mod: Any) -> None:
        if torch_mod.cuda.is_available():
            torch_mod.backends.cuda.matmul.allow_tf32 = True
            torch_mod.backends.cudnn.allow_tf32 = True
            # CRÍTICO: mantener cudnn.benchmark = False. El vocoder Conv1d recibe largos T distintos
            # en cada oración; con True, cuDNN re-benchmarkea ~15 algoritmos por frase (+8 a 13 s).
            torch_mod.backends.cudnn.benchmark = False
            torch_mod.set_float32_matmul_precision("high")

    def _resolve_local_snapshot_or_id(self, model_id: str) -> str:
        """Si el modelo ya fue descargado en la caché local de HF, usa su carpeta en SSD (100% offline)."""
        if os.path.isdir(model_id):
            return model_id
        try:
            from huggingface_hub import snapshot_download

            local_dir = snapshot_download(
                repo_id=model_id,
                local_files_only=True,
            )
            if local_dir and os.path.isdir(local_dir):
                return local_dir
        except (ImportError, OSError, ValueError) as exc:
            logger.debug("Modelo %s aún no está completo en caché offline: %s", model_id, exc)
        return model_id

    def _patch_mimi_encoder_compat(self) -> None:
        """Compatibilidad con cambios de MimiModel y rope_parameters en transformers 5.16+."""
        try:
            import torch
            from qwen_tts import _transformers_compat as qcompat
            from qwen_tts.core.tokenizer_12hz import modeling_qwen3_tts_tokenizer_v2 as tok_v2
            from transformers import MimiModel
            from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

            def _safe_default_rope_parameters(
                config: Any,
                device: Any = None,
                seq_len: Any = None,
                layer_type: Any = None,
            ) -> tuple[Any, float]:
                del seq_len, layer_type
                rope_params = getattr(config, "rope_parameters", None) or {}
                base = getattr(config, "rope_theta", None)
                if base is None and isinstance(rope_params, dict):
                    base = rope_params.get("rope_theta", 10000.0)
                if base is None:
                    base = 10000.0
                partial_rotary_factor = getattr(config, "partial_rotary_factor", None)
                if partial_rotary_factor is None and isinstance(rope_params, dict):
                    partial_rotary_factor = rope_params.get("partial_rotary_factor", 1.0)
                if partial_rotary_factor is None:
                    partial_rotary_factor = 1.0
                head_dim = getattr(config, "head_dim", None) or (
                    config.hidden_size // config.num_attention_heads
                )
                dim = int(head_dim * partial_rotary_factor)
                inv_freq = 1.0 / (
                    base
                    ** (
                        torch.arange(0, dim, 2, dtype=torch.int64).to(
                            device=device, dtype=torch.float
                        )
                        / dim
                    )
                )
                return inv_freq, 1.0

            qcompat._default_rope_parameters = _safe_default_rope_parameters
            qcompat._PATCHED = True
            ROPE_INIT_FUNCTIONS["default"] = _safe_default_rope_parameters

            if isinstance(getattr(MimiModel, "upsample", None), property):
                def _compat_encoder_init(enc_self: Any, config: Any) -> None:
                    MimiModel.__init__(enc_self, config)
                    enc_self.config = config
                    enc_self.decoder = None
                    enc_self.post_init()

                tok_v2.Qwen3TTSTokenizerV2Encoder.__init__ = _compat_encoder_init
        except ImportError:
            pass

    def _extract_supported_languages(self, base_qwen_model: Any) -> None:
        inner = getattr(base_qwen_model, "model", base_qwen_model)
        if hasattr(inner, "get_supported_languages"):
            try:
                langs = inner.get_supported_languages()
                if langs:
                    ordered = [str(x).capitalize() for x in langs]
                    if "Spanish" in ordered:
                        ordered.remove("Spanish")
                        ordered.insert(0, "Spanish")
                    if "Auto" not in ordered:
                        ordered.insert(1, "Auto")
                    self._supported_languages = tuple(dict.fromkeys(ordered))
            except (RuntimeError, TypeError, ValueError, AttributeError) as exc:
                logger.debug("No se pudo consultar get_supported_languages(): %s", exc)

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model

        try:
            import torch
        except ImportError as exc:
            raise EngineExecutionError(
                "PyTorch no está instalado. Ejecuta ./start.sh o start.ps1."
            ) from exc

        device = self._settings.device
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise EngineExecutionError(
                "Se seleccionó GPU CUDA pero PyTorch no detecta CUDA activo. "
                "Instala torch con '--index-url https://download.pytorch.org/whl/cu128' "
                "o cambia el dispositivo a 'cpu' en la pestaña Motor y Hardware."
            )

        self._enable_cuda_fast_flags(torch)
        self._patch_mimi_encoder_compat()
        dtype = self._resolve_torch_dtype(torch, self._settings.dtype)
        attn_impl = self._resolve_attn_impl(self._settings.attn_implementation, device)

        # Ruta rápida en GPU NVIDIA: FasterQwen3TTS con captura de CUDA Graphs + StaticCache
        resolved_model_path = self._resolve_local_snapshot_or_id(self._settings.model_id)
        if device.startswith("cuda") and importlib.util.find_spec("faster_qwen3_tts") is not None:
            from faster_qwen3_tts import FasterQwen3TTS

            static_max_seq = min(1536, max(768, int(self._settings.max_new_tokens) + 256))
            logger.info(
                "Cargando %s con FasterQwen3TTS (CUDA Graphs, device=%s, dtype=%s, attn=%s, max_seq=%d)...",
                self._settings.model_id,
                device,
                self._settings.dtype,
                attn_impl,
                static_max_seq,
            )
            try:
                faster_model = FasterQwen3TTS.from_pretrained(
                    model_name=resolved_model_path,
                    device=device,
                    dtype=dtype,
                    attn_implementation=attn_impl,
                    max_seq_len=static_max_seq,
                )
                logger.info("Capturando CUDA Graphs en GPU (warmup inicial único)...")
                faster_model.warmup(prefill_len=96)
                # Pre-inicializar workspace cuDNN del vocoder Conv1d
                dummy_codes = torch.zeros((1, 16, 16), dtype=torch.long, device=device)
                faster_model.speech_tokenizer.decode({"audio_codes": dummy_codes})
            except Exception as exc:
                raise EngineExecutionError(
                    f"Error al inicializar FasterQwen3TTS ({self._settings.model_id}): {exc}"
                ) from exc

            self._extract_supported_languages(faster_model.model)
            self._model = faster_model
            self._using_cuda_graphs = True
            logger.info(
                "FasterQwen3TTS listo en %s con CUDA Graphs capturados.",
                device,
            )
            return self._model

        # Ruta fallback (CPU o entorno sin faster-qwen3-tts)
        try:
            from qwen_tts import Qwen3TTSModel
        except ImportError as exc:
            raise EngineExecutionError(
                "No se encontró 'faster-qwen3-tts' ni 'qwen-tts'. Ejecuta ./start.sh."
            ) from exc

        if device.startswith("cpu") and self._settings.dtype != "float32":
            logger.info("Forzando float32 para ejecución en CPU.")
            dtype = torch.float32

        logger.info(
            "Cargando %s (modo estándar sin CUDA Graphs) en %s (dtype=%s)...",
            self._settings.model_id,
            device,
            self._settings.dtype,
        )
        load_kwargs: dict[str, Any] = {
            "device_map": device,
            "dtype": dtype,
            "attn_implementation": attn_impl,
        }
        try:
            std_model = Qwen3TTSModel.from_pretrained(self._settings.model_id, **load_kwargs)
        except TypeError:
            load_kwargs.pop("attn_implementation", None)
            std_model = Qwen3TTSModel.from_pretrained(self._settings.model_id, **load_kwargs)
        except Exception as exc:
            raise EngineExecutionError(f"Error al cargar {self._settings.model_id}: {exc}") from exc

        self._extract_supported_languages(std_model)
        self._model = std_model
        self._using_cuda_graphs = False
        return self._model

    def _purge_faster_voice_cache(self, audio_path_str: str) -> None:
        if self._model is not None and hasattr(self._model, "_voice_prompt_cache"):
            cache: dict[Any, Any] = self._model._voice_prompt_cache
            stale_keys = [k for k in cache if isinstance(k, tuple) and k and k[0] == audio_path_str]
            for k in stale_keys:
                cache.pop(k, None)

    def _sync_voice_mtime(self, voice: VoiceProfile) -> None:
        prev = self._voice_mtimes.get(voice.id)
        if prev is not None and prev != voice.mtime_ns:
            self._prompt_cache.pop(voice.id, None)
            self._purge_faster_voice_cache(str(voice.audio_path))
        self._voice_mtimes[voice.id] = voice.mtime_ns

    def _get_or_create_std_prompt(
        self,
        model: Any,
        voice: VoiceProfile,
        x_vector_only_mode: bool,
    ) -> Any:
        cached = self._prompt_cache.get(voice.id)
        if (
            cached is not None
            and cached.mtime_ns == voice.mtime_ns
            and cached.x_vector_only_mode == x_vector_only_mode
        ):
            return cached.prompt

        if not hasattr(model, "create_voice_clone_prompt"):
            return None

        prompt_kwargs: dict[str, Any] = {
            "ref_audio": str(voice.audio_path),
            "x_vector_only_mode": x_vector_only_mode,
        }
        if voice.transcript:
            prompt_kwargs["ref_text"] = voice.transcript

        prompt = model.create_voice_clone_prompt(**prompt_kwargs)
        self._prompt_cache[voice.id] = _CachedVoicePrompt(
            mtime_ns=voice.mtime_ns,
            x_vector_only_mode=x_vector_only_mode,
            prompt=prompt,
        )
        return prompt

    def synthesize(
        self,
        text: str,
        voice: VoiceProfile,
        params: GenerationParams,
    ) -> RawWaveform:
        model = self._ensure_loaded()
        self._sync_voice_mtime(voice)

        try:
            if self._using_cuda_graphs:
                # FasterQwen3TTS cachea internamente (ref_audio, ref_text, xvec_only, append_silence)
                # y añade 0.5 s de silencio final para que no se cuele el último fonema de referencia.
                max_tokens = min(
                    int(params.max_new_tokens),
                    max(128, int(getattr(model, "max_seq_len", 1024)) - 200),
                )
                wavs, sr = model.generate_voice_clone(
                    text=text,
                    language=params.language,
                    ref_audio=str(voice.audio_path),
                    ref_text=voice.transcript if not params.x_vector_only_mode else "",
                    max_new_tokens=max_tokens,
                    temperature=params.temperature,
                    top_k=params.top_k,
                    top_p=params.top_p,
                    repetition_penalty=params.repetition_penalty,
                    xvec_only=params.x_vector_only_mode,
                    append_silence=True,
                )
                self._prompt_cache[voice.id] = _CachedVoicePrompt(
                    mtime_ns=voice.mtime_ns,
                    x_vector_only_mode=params.x_vector_only_mode,
                    prompt=True,
                )
            else:
                prompt = self._get_or_create_std_prompt(model, voice, params.x_vector_only_mode)
                gen_kwargs: dict[str, Any] = {
                    "text": text,
                    "language": params.language,
                    "temperature": params.temperature,
                    "top_p": params.top_p,
                    "top_k": params.top_k,
                    "repetition_penalty": params.repetition_penalty,
                    "max_new_tokens": params.max_new_tokens,
                }
                if prompt is not None:
                    gen_kwargs["voice_clone_prompt"] = prompt
                else:
                    gen_kwargs["ref_audio"] = str(voice.audio_path)
                    gen_kwargs["x_vector_only_mode"] = params.x_vector_only_mode
                    if not params.x_vector_only_mode and voice.transcript:
                        gen_kwargs["ref_text"] = voice.transcript

                sig = inspect.signature(model.generate_voice_clone)
                accepts_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
                if not accepts_var_kw:
                    gen_kwargs = {k: v for k, v in gen_kwargs.items() if k in sig.parameters}
                wavs, sr = model.generate_voice_clone(**gen_kwargs)
        except EngineExecutionError:
            raise
        except Exception as exc:
            raise EngineExecutionError(f"Fallo en síntesis Qwen3-TTS: {exc}") from exc

        first = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
        if hasattr(first, "detach"):
            arr = first.detach().cpu().float().numpy()
        else:
            arr = np.asarray(first, dtype=np.float32)

        arr = np.squeeze(arr).astype("<f4", copy=False)
        return RawWaveform(pcm_f32_le=arr.tobytes(), sample_rate=int(sr))

    def warm_voice(self, voice: VoiceProfile, x_vector_only_mode: bool) -> None:
        model = self._ensure_loaded()
        self._sync_voice_mtime(voice)
        effective_x_vec = x_vector_only_mode or not voice.has_transcript

        if self._using_cuda_graphs:
            # Pre-puebla _voice_prompt_cache de FasterQwen3TTS sin generar audio largo
            input_ids = model.model._tokenize_texts([model.model._build_assistant_text("Hola.")])
            model._resolve_voice_clone_prompt_from_reference(
                input_ids=input_ids,
                ref_audio=str(voice.audio_path),
                ref_text=voice.transcript if not effective_x_vec else "",
                xvec_only=effective_x_vec,
                append_silence=True,
            )
            self._prompt_cache[voice.id] = _CachedVoicePrompt(
                mtime_ns=voice.mtime_ns,
                x_vector_only_mode=effective_x_vec,
                prompt=True,
            )
        else:
            self._get_or_create_std_prompt(model, voice, effective_x_vec)

    def invalidate_voice(self, voice_id: str) -> None:
        self._prompt_cache.pop(voice_id, None)
        self._voice_mtimes.pop(voice_id, None)
        if self._model is not None and hasattr(self._model, "_voice_prompt_cache"):
            cache: dict[Any, Any] = self._model._voice_prompt_cache
            stale = [
                k
                for k in cache
                if isinstance(k, tuple)
                and k
                and os.path.splitext(os.path.basename(str(k[0])))[0] == voice_id
            ]
            for k in stale:
                cache.pop(k, None)

    def configure_and_load(self, settings: RuntimeSettings, preload: bool = True) -> EngineStatus:
        needs_reload = self._model is not None and self._settings.requires_engine_reload(settings)
        self._settings = settings
        if needs_reload:
            self.unload()
        if preload:
            self._ensure_loaded()
        return self.status()

    def unload(self) -> EngineStatus:
        self._prompt_cache.clear()
        self._voice_mtimes.clear()
        self._model = None
        self._using_cuda_graphs = False
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except ImportError:
            pass
        logger.info("Modelo descargado de VRAM y caché CUDA liberada.")
        return self.status()

    def status(self) -> EngineStatus:
        gpu_name = "CPU / No detectada"
        alloc_mb = 0.0
        reserved_mb = 0.0
        total_mb = 0.0
        try:
            import torch

            if torch.cuda.is_available():
                idx = 0
                if ":" in self._settings.device:
                    try:
                        idx = int(self._settings.device.split(":")[1])
                    except ValueError:
                        idx = 0
                gpu_name = torch.cuda.get_device_name(idx)
                alloc_mb = round(torch.cuda.memory_allocated(idx) / (1024 * 1024), 1)
                reserved_mb = round(torch.cuda.memory_reserved(idx) / (1024 * 1024), 1)
                props = torch.cuda.get_device_properties(idx)
                total_mb = round(props.total_memory / (1024 * 1024), 1)
        except (ImportError, RuntimeError, ValueError) as exc:
            logger.debug("Sin métricas CUDA disponibles: %s", exc)

        engine_label = (
            "faster-qwen3-tts (CUDA Graphs)"
            if self._using_cuda_graphs
            else "qwen3-tts"
        )
        return EngineStatus(
            loaded=self._model is not None,
            engine_name=engine_label,
            model_id=self._settings.model_id,
            device=self._settings.device,
            dtype=self._settings.dtype,
            attn_implementation=self._settings.attn_implementation,
            gpu_name=gpu_name,
            vram_allocated_mb=alloc_mb,
            vram_reserved_mb=reserved_mb,
            vram_total_mb=total_mb,
            cached_voices=tuple(sorted(self._prompt_cache.keys())),
            supported_languages=self._supported_languages,
        )
