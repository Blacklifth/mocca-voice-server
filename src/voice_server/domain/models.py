"""Modelos y reglas puras del dominio (100% stdlib, sin PyTorch ni FastAPI)."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from voice_server.domain.exceptions import InvalidParameterError

VOICE_ID_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")

MODEL_0_6B = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
MODEL_1_7B = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"

KNOWN_MODELS: tuple[str, ...] = (
    MODEL_0_6B,
    MODEL_1_7B,
)

SUPPORTED_LANGUAGES: tuple[str, ...] = (
    "Spanish",
    "Auto",
    "English",
    "Japanese",
    "Chinese",
    "Korean",
    "Portuguese",
    "French",
    "German",
    "Italian",
    "Russian",
)

LANGUAGE_LABELS_ES: dict[str, str] = {
    "Spanish": "Español",
    "Auto": "Automático",
    "English": "Inglés",
    "Japanese": "Japonés",
    "Chinese": "Chino",
    "Korean": "Coreano",
    "Portuguese": "Portugués",
    "French": "Francés",
    "German": "Alemán",
    "Italian": "Italiano",
    "Russian": "Ruso",
}

# Alias cortos (ej. Kokoro usa "e" para español en el placeholder de Mocca; ISO-639 usa "es")
LANGUAGE_ALIASES: dict[str, str] = {
    "e": "Spanish",
    "es": "Spanish",
    "spa": "Spanish",
    "español": "Spanish",
    "espanol": "Spanish",
    "spanish": "Spanish",
    "auto": "Auto",
    "automático": "Auto",
    "automatico": "Auto",
    "en": "English",
    "eng": "English",
    "inglés": "English",
    "ingles": "English",
    "english": "English",
    "ja": "Japanese",
    "jp": "Japanese",
    "japonés": "Japanese",
    "japones": "Japanese",
    "japanese": "Japanese",
    "zh": "Chinese",
    "chino": "Chinese",
    "chinese": "Chinese",
    "ko": "Korean",
    "coreano": "Korean",
    "korean": "Korean",
    "pt": "Portuguese",
    "portugués": "Portuguese",
    "portugues": "Portuguese",
    "portuguese": "Portuguese",
    "fr": "French",
    "francés": "French",
    "frances": "French",
    "french": "French",
    "de": "German",
    "alemán": "German",
    "aleman": "German",
    "german": "German",
    "it": "Italian",
    "italiano": "Italian",
    "italian": "Italian",
    "ru": "Russian",
    "ruso": "Russian",
    "russian": "Russian",
}


@dataclass(frozen=True)
class DetectedHardware:
    """Capacidades físicas detectadas en el equipo donde corre el servidor."""

    accelerator: str  # "cuda" | "mps" | "cpu"
    device_id: str  # "cuda:0" | "mps" | "cpu"
    device_name: str
    vram_total_mb: float
    system_ram_gb: float
    compute_capability: tuple[int, int] | None = None

    @property
    def supports_bfloat16(self) -> bool:
        if self.accelerator != "cuda" or self.compute_capability is None:
            return False
        return self.compute_capability >= (8, 0)

    @property
    def supports_cuda_graphs(self) -> bool:
        return self.accelerator == "cuda"

    @property
    def architecture_summary(self) -> str:
        if self.accelerator == "cuda" and self.compute_capability is not None:
            major, minor = self.compute_capability
            bf16_note = "bfloat16 nativo" if self.supports_bfloat16 else "usa float16"
            return f"CUDA Compute {major}.{minor} ({bf16_note})"
        if self.accelerator == "mps":
            return "Apple Metal Performance Shaders (MPS)"
        return "Ejecución en procesador (CPU)"


@dataclass(frozen=True)
class HardwareRecommendation:
    """Decisión automática calculada a partir del hardware detectado."""

    tier_title: str
    rationale: str
    model_id: str
    device: str
    dtype: str
    attn_implementation: str
    max_new_tokens: int


def recommend_for_hardware(hw: DetectedHardware) -> HardwareRecommendation:
    """Selecciona modelo, precisión y límites óptimos para cualquier equipo sin perfiles fijos."""
    vram_gb = hw.vram_total_mb / 1024.0

    # 1. GPU NVIDIA con >= 11.5 GB de VRAM -> Modelo completo 1.7B
    if hw.accelerator == "cuda" and hw.vram_total_mb >= 11776.0:
        dtype = "bfloat16" if hw.supports_bfloat16 else "float16"
        return HardwareRecommendation(
            tier_title=f"Alta capacidad (1.7B · {dtype} · CUDA Graphs)",
            rationale=(
                f"Se detectaron {vram_gb:.1f} GB de VRAM en {hw.device_name}. "
                "El equipo cuenta con holgura suficiente para ejecutar el modelo completo de 1.7B "
                "con máxima riqueza vocal en tiempo real."
            ),
            model_id=MODEL_1_7B,
            device=hw.device_id,
            dtype=dtype,
            attn_implementation="sdpa",
            max_new_tokens=1280,
        )

    # 2. GPU NVIDIA entre 3.8 GB y < 11.5 GB de VRAM -> Modelo ágil 0.6B
    if hw.accelerator == "cuda" and hw.vram_total_mb >= 3891.0:
        dtype = "bfloat16" if hw.supports_bfloat16 else "float16"
        return HardwareRecommendation(
            tier_title=f"Baja latencia equilibrada (0.6B · {dtype} · CUDA Graphs)",
            rationale=(
                f"Se detectaron {vram_gb:.1f} GB de VRAM en {hw.device_name}. "
                "Se seleccionó el modelo ligero de 0.6B (~2,3 GB VRAM) para garantizar respuesta "
                "en tiempo real dejando memoria libre al navegador y otras aplicaciones."
            ),
            model_id=MODEL_0_6B,
            device=hw.device_id,
            dtype=dtype,
            attn_implementation="sdpa",
            max_new_tokens=768,
        )

    # 3. Apple Silicon con memoria unificada >= 8 GB
    if hw.accelerator == "mps" and hw.system_ram_gb >= 8.0:
        return HardwareRecommendation(
            tier_title="Aceleración Apple Metal (0.6B · float16 · MPS)",
            rationale=(
                f"Se detectó aceleración Apple Silicon con {hw.system_ram_gb:.1f} GB de memoria unificada. "
                "Se seleccionó el modelo ligero 0.6B en precisión float16."
            ),
            model_id=MODEL_0_6B,
            device="mps",
            dtype="float16",
            attn_implementation="eager",
            max_new_tokens=768,
        )

    # 4. Equipo sin GPU dedicada suficiente -> Modo compatibilidad CPU
    return HardwareRecommendation(
        tier_title="Compatibilidad en procesador (0.6B · float32 · CPU)",
        rationale=(
            "No se detectó una GPU dedicada con al menos 4 GB de VRAM disponible. "
            f"Se ejecutará el modelo ligero 0.6B usando la RAM del sistema ({hw.system_ram_gb:.1f} GB); "
            "la generación tardará varios segundos por oración."
        ),
        model_id=MODEL_0_6B,
        device="cpu",
        dtype="float32",
        attn_implementation="eager",
        max_new_tokens=512,
    )


def validate_voice_id(voice_id: str) -> str:
    """Valida que el ID de voz sea un nombre seguro sin traversal de rutas."""
    cleaned = voice_id.strip()
    if not VOICE_ID_PATTERN.match(cleaned):
        raise InvalidParameterError(
            "El identificador de voz solo puede contener letras, números, guiones y guion bajo "
            "(1 a 64 caracteres, empezando por letra o número)."
        )
    return cleaned


def normalize_language(raw: str | None, fallback: str = "Spanish") -> str:
    """Normaliza códigos cortos ('e', 'es', 'Español') al nombre esperado por Qwen3-TTS."""
    if raw is None or not raw.strip():
        return fallback
    stripped = raw.strip()
    lower = stripped.lower()
    if lower in LANGUAGE_ALIASES:
        return LANGUAGE_ALIASES[lower]
    short_key = lower.split("-")[0].split("_")[0]
    if short_key in LANGUAGE_ALIASES:
        return LANGUAGE_ALIASES[short_key]
    for lang in SUPPORTED_LANGUAGES:
        if lang.lower() == lower:
            return lang
    return stripped


@dataclass(frozen=True)
class VoiceProfile:
    """Perfil de voz clonable basado en un audio de referencia y su transcripción."""

    id: str
    audio_path: Path
    transcript: str
    mtime_ns: int = 0

    @property
    def has_transcript(self) -> bool:
        return bool(self.transcript.strip())


@dataclass(frozen=True)
class RuntimeSettings:
    """Configuración viva del servidor persistida en `data/runtime_settings.json`.

    Cuando `hardware_mode == "auto"`, los campos de hardware (`model_id`, `device`,
    `dtype`, `attn_implementation`) se ajustan automáticamente según el equipo detectado.
    """

    hardware_mode: str = "auto"  # "auto" | "manual"
    model_id: str = MODEL_0_6B
    device: str = "cuda:0"
    dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"
    preload_on_startup: bool = False

    default_voice: str = ""
    fallback_to_default_voice: bool = True
    default_language: str = "Spanish"
    x_vector_only_mode: bool = False

    temperature: float = 0.80
    top_p: float = 0.95
    top_k: int = 50
    repetition_penalty: float = 1.05
    max_new_tokens: int = 768
    base_speed: float = 1.0

    def validated(self) -> RuntimeSettings:
        """Valida rangos y normaliza valores para evitar estados corruptos."""
        if self.hardware_mode not in ("auto", "manual"):
            raise InvalidParameterError(f"Modo de hardware inválido: {self.hardware_mode}")
        if self.dtype not in ("bfloat16", "float16", "float32"):
            raise InvalidParameterError(f"Precisión dtype no soportada: {self.dtype}")
        if self.attn_implementation not in ("sdpa", "flash_attention_2", "eager"):
            raise InvalidParameterError(
                f"Implementación de atención no soportada: {self.attn_implementation}"
            )
        if not (0.1 <= self.temperature <= 1.5):
            raise InvalidParameterError("temperature debe estar entre 0.1 y 1.5.")
        if not (0.1 <= self.top_p <= 1.0):
            raise InvalidParameterError("top_p debe estar entre 0.1 y 1.0.")
        if not (1 <= int(self.top_k) <= 100):
            raise InvalidParameterError("top_k debe estar entre 1 y 100.")
        if not (1.0 <= self.repetition_penalty <= 1.5):
            raise InvalidParameterError("repetition_penalty debe estar entre 1.0 y 1.5.")
        if not (128 <= int(self.max_new_tokens) <= 4096):
            raise InvalidParameterError("max_new_tokens debe estar entre 128 y 4096.")
        if not (0.5 <= self.base_speed <= 2.0):
            raise InvalidParameterError("base_speed debe estar entre 0.5 y 2.0.")
        if not self.model_id.strip():
            raise InvalidParameterError("model_id no puede estar vacío.")
        if not self.device.strip():
            raise InvalidParameterError("device no puede estar vacío.")

        return replace(
            self,
            model_id=self.model_id.strip(),
            device=self.device.strip(),
            default_voice=self.default_voice.strip(),
            default_language=normalize_language(self.default_language, fallback="Spanish"),
            top_k=int(self.top_k),
            max_new_tokens=int(self.max_new_tokens),
            temperature=round(float(self.temperature), 3),
            top_p=round(float(self.top_p), 3),
            repetition_penalty=round(float(self.repetition_penalty), 3),
            base_speed=round(float(self.base_speed), 3),
        )

    def with_recommendation(self, rec: HardwareRecommendation) -> RuntimeSettings:
        """Aplica la recomendación automática conservando las preferencias de voz y sliders."""
        return replace(
            self,
            hardware_mode="auto",
            model_id=rec.model_id,
            device=rec.device,
            dtype=rec.dtype,
            attn_implementation=rec.attn_implementation,
            max_new_tokens=rec.max_new_tokens,
        ).validated()

    def requires_engine_reload(self, other: RuntimeSettings) -> bool:
        """Indica si el cambio entre dos configuraciones exige recargar pesos en memoria."""
        return (
            self.model_id != other.model_id
            or self.device != other.device
            or self.dtype != other.dtype
            or self.attn_implementation != other.attn_implementation
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RuntimeSettings:
        migrated = dict(raw)
        # Migración limpia si venía de una versión previa con hardware_preset
        if "hardware_mode" not in migrated and "hardware_preset" in migrated:
            migrated["hardware_mode"] = (
                "manual" if migrated.get("hardware_preset") == "custom" else "auto"
            )
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in migrated.items() if k in allowed}
        return cls(**filtered).validated()


@dataclass(frozen=True)
class GenerationParams:
    """Parámetros efectivos de una llamada individual de síntesis."""

    language: str
    x_vector_only_mode: bool
    temperature: float
    top_p: float
    top_k: int
    repetition_penalty: int | float
    max_new_tokens: int
    speed: float = 1.0


@dataclass(frozen=True)
class RawWaveform:
    """Audio crudo mono en PCM float32 little-endian (`<f4`) sin acoplar librerías externas."""

    pcm_f32_le: bytes
    sample_rate: int

    @property
    def num_samples(self) -> int:
        return len(self.pcm_f32_le) // 4

    @property
    def duration_seconds(self) -> float:
        if self.sample_rate <= 0:
            return 0.0
        return self.num_samples / self.sample_rate


@dataclass(frozen=True)
class SynthesisResult:
    """Resultado final codificado en WAV listo para entregar a Mocca o Gradio."""

    wav_bytes: bytes
    sample_rate: int
    duration_seconds: float
    elapsed_ms: int
    voice_id: str


@dataclass(frozen=True)
class EngineStatus:
    """Estado de diagnóstico del motor y consumo de memoria de video (VRAM)."""

    loaded: bool
    engine_name: str
    model_id: str
    device: str
    dtype: str
    attn_implementation: str
    gpu_name: str
    vram_allocated_mb: float
    vram_reserved_mb: float
    vram_total_mb: float
    cached_voices: tuple[str, ...]
    supported_languages: tuple[str, ...]
