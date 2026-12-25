"""Caso de uso principal: síntesis de voz con resolución de perfil, cola de GPU y WSOLA speed."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass

from voice_server.application.manage_settings import ManageSettingsUseCase
from voice_server.domain.exceptions import (
    EmptyTextError,
    InvalidParameterError,
    NoVoicesConfiguredError,
    VoiceNotFoundError,
)
from voice_server.domain.models import (
    GenerationParams,
    RawWaveform,
    SynthesisResult,
    VoiceProfile,
    normalize_language,
)
from voice_server.domain.ports import AudioCodecPort, TtsEnginePort, VoiceRepositoryPort
from voice_server.domain.text_normalizer import (
    estimate_max_tokens_for_text,
    normalize_text_for_tts,
)

logger = logging.getLogger(__name__)

MAX_INPUT_CHARS = 4000
SILENT_FALLBACK_SAMPLE_RATE = 24000
SILENT_FALLBACK_DURATION_SEC = 0.03  # 30 ms de silencio PCM válido para Web Audio decodeAudioData


@dataclass(frozen=True)
class SynthesizeCommand:
    """Solicitud de síntesis proveniente de la API OpenAI (Mocca) o del Estudio Gradio."""

    text: str
    voice_id: str | None = None
    speed_multiplier: float = 1.0
    language_override: str | None = None
    # Overrides opcionales para probar sliders en Gradio sin sobrescribir la config global aún
    x_vector_only_override: bool | None = None
    temperature_override: float | None = None
    top_p_override: float | None = None
    top_k_override: int | None = None
    repetition_penalty_override: float | None = None
    max_new_tokens_override: int | None = None
    base_speed_override: float | None = None


class SynthesizeSpeechUseCase:
    """Coordina la síntesis garantizando acceso exclusivo a la GPU y ajuste limpio de velocidad."""

    def __init__(
        self,
        engine: TtsEnginePort,
        voice_repo: VoiceRepositoryPort,
        audio_codec: AudioCodecPort,
        settings_use_case: ManageSettingsUseCase,
        gpu_lock: asyncio.Lock,
    ) -> None:
        self._engine = engine
        self._voices = voice_repo
        self._codec = audio_codec
        self._settings = settings_use_case
        self._gpu_lock = gpu_lock

    def _resolve_voice(self, requested_voice: str | None) -> VoiceProfile:
        voices = self._voices.list_voices()
        if not voices:
            raise NoVoicesConfiguredError(
                "No hay ninguna voz en 'voices/'. Abre http://localhost:8880/ui -> "
                "'Gestor de Voces' para grabar o subir tus 5-10 segundos de referencia."
            )

        by_id = {v.id: v for v in voices}
        settings = self._settings.current
        req = (requested_voice or "").strip()

        if req and req.lower() != "default":
            if req in by_id:
                return by_id[req]
            if not settings.fallback_to_default_voice:
                raise VoiceNotFoundError(
                    f"La voz '{req}' no existe. Voces disponibles: {', '.join(by_id.keys())}"
                )
            logger.warning(
                "La voz '%s' no existe; usando voz predeterminada porque fallback_to_default_voice=True.",
                req,
            )

        if settings.default_voice and settings.default_voice in by_id:
            return by_id[settings.default_voice]

        return voices[0]

    async def execute(self, cmd: SynthesizeCommand) -> SynthesisResult:
        text = cmd.text.strip()
        if not text:
            raise EmptyTextError("El texto a sintetizar no puede estar vacío.")
        if len(text) > MAX_INPUT_CHARS:
            raise InvalidParameterError(
                f"El texto supera el máximo permitido de {MAX_INPUT_CHARS} caracteres."
            )
        if not (0.25 <= cmd.speed_multiplier <= 4.0):
            raise InvalidParameterError("speed debe estar entre 0.25 y 4.0.")

        voice = self._resolve_voice(cmd.voice_id)
        cfg = self._settings.current
        target_language = normalize_language(cmd.language_override, fallback=cfg.default_language)
        normalized_text = normalize_text_for_tts(text, language=target_language)
        if not normalized_text:
            # Si el fragmento solo contenía separadores de tabla (ej. ":--- :---:"), bordes ASCII
            # o emojis sueltos, NO devolvemos HTTP 400 (eso haría que Mocca dispare fallback a la
            # voz robótica del navegador). En su lugar devolvemos 30 ms de silencio digital válido
            # sin tocar la GPU (0 ms de inferencia).
            silent_samples = int(SILENT_FALLBACK_SAMPLE_RATE * SILENT_FALLBACK_DURATION_SEC)
            silent_waveform = RawWaveform(
                pcm_f32_le=b"\x00\x00\x00\x00" * silent_samples,
                sample_rate=SILENT_FALLBACK_SAMPLE_RATE,
            )
            wav_bytes, duration_sec = await asyncio.to_thread(
                self._codec.encode_wav,
                silent_waveform,
                1.0,
            )
            logger.info(
                "Fragmento simbólico omitido sin usar GPU (silencio %.0fms): entrada=%r",
                duration_sec * 1000,
                text[:80],
            )
            return SynthesisResult(
                wav_bytes=wav_bytes,
                sample_rate=SILENT_FALLBACK_SAMPLE_RATE,
                duration_seconds=duration_sec,
                elapsed_ms=0,
                voice_id=voice.id,
            )

        effective_base_speed = (
            cmd.base_speed_override if cmd.base_speed_override is not None else cfg.base_speed
        )
        final_speed = max(0.5, min(2.0, round(effective_base_speed * cmd.speed_multiplier, 3)))

        effective_x_vec = (
            cmd.x_vector_only_override
            if cmd.x_vector_only_override is not None
            else cfg.x_vector_only_mode
        )
        # Si la voz no tiene transcripción guardada, forzamos x_vector_only_mode=True para no fallar
        if not voice.has_transcript and not effective_x_vec:
            logger.info(
                "La voz '%s' no tiene transcripción; activando x_vector_only_mode automáticamente.",
                voice.id,
            )
            effective_x_vec = True

        configured_max_tokens = int(
            cmd.max_new_tokens_override
            if cmd.max_new_tokens_override is not None
            else cfg.max_new_tokens
        )
        safe_max_tokens = estimate_max_tokens_for_text(normalized_text, configured_max_tokens)

        params = GenerationParams(
            language=target_language,
            x_vector_only_mode=effective_x_vec,
            temperature=(
                cmd.temperature_override if cmd.temperature_override is not None else cfg.temperature
            ),
            top_p=cmd.top_p_override if cmd.top_p_override is not None else cfg.top_p,
            top_k=int(cmd.top_k_override if cmd.top_k_override is not None else cfg.top_k),
            repetition_penalty=(
                cmd.repetition_penalty_override
                if cmd.repetition_penalty_override is not None
                else cfg.repetition_penalty
            ),
            max_new_tokens=safe_max_tokens,
            speed=final_speed,
        )

        started = time.perf_counter()
        async with self._gpu_lock:
            raw_waveform = await asyncio.to_thread(
                self._engine.synthesize,
                normalized_text,
                voice,
                params,
            )

        wav_bytes, duration_sec = await asyncio.to_thread(
            self._codec.encode_wav,
            raw_waveform,
            params.speed,
        )
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        logger.info(
            "Síntesis completada: voz=%s idioma=%s speed=%.2fx dur=%.2fs tiempo=%dms",
            voice.id,
            params.language,
            params.speed,
            duration_sec,
            elapsed_ms,
        )
        return SynthesisResult(
            wav_bytes=wav_bytes,
            sample_rate=raw_waveform.sample_rate,
            duration_seconds=duration_sec,
            elapsed_ms=elapsed_ms,
            voice_id=voice.id,
        )
