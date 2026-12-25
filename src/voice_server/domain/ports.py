"""Puertos (interfaces) de la Arquitectura Hexagonal usando typing.Protocol."""

from __future__ import annotations

from typing import Protocol

from voice_server.domain.models import (
    DetectedHardware,
    EngineStatus,
    GenerationParams,
    RawWaveform,
    RuntimeSettings,
    VoiceProfile,
)


class HardwareProbePort(Protocol):
    """Puerto de salida para inspeccionar el acelerador (GPU/MPS/CPU) y memoria del equipo."""

    def detect(self) -> DetectedHardware:
        ...


class TtsEnginePort(Protocol):
    """Puerto de salida hacia el motor neuronal de clonación de voz (Qwen3-TTS, Fake, etc.)."""

    def synthesize(
        self,
        text: str,
        voice: VoiceProfile,
        params: GenerationParams,
    ) -> RawWaveform:
        """Sintetiza `text` clonando `voice` con los parámetros indicados."""
        ...

    def warm_voice(self, voice: VoiceProfile, x_vector_only_mode: bool) -> None:
        """Pre-calcula y cachea la huella acústica de `voice` en memoria."""
        ...

    def invalidate_voice(self, voice_id: str) -> None:
        """Elimina la huella cacheada de `voice_id` tras editar o borrar su .wav."""
        ...

    def configure_and_load(self, settings: RuntimeSettings, preload: bool = True) -> EngineStatus:
        """Actualiza configuración de hardware y opcionalmente carga/recarga pesos en VRAM."""
        ...

    def unload(self) -> EngineStatus:
        """Descarga el modelo de la VRAM y limpia la caché CUDA."""
        ...

    def status(self) -> EngineStatus:
        """Devuelve métricas actuales de estado, VRAM e idiomas soportados."""
        ...


class VoiceRepositoryPort(Protocol):
    """Puerto de salida para descubrir, guardar y eliminar muestras de voz."""

    def list_voices(self) -> list[VoiceProfile]:
        ...

    def get_voice(self, voice_id: str) -> VoiceProfile | None:
        ...

    def save_voice(self, voice_id: str, wav_bytes: bytes, transcript: str) -> VoiceProfile:
        ...

    def delete_voice(self, voice_id: str) -> bool:
        ...


class SettingsRepositoryPort(Protocol):
    """Puerto de salida para persistir la configuración viva ajustada desde la UI."""

    def load(self) -> RuntimeSettings:
        ...

    def save(self, settings: RuntimeSettings) -> None:
        ...


class AudioCodecPort(Protocol):
    """Puerto de salida para ajuste de velocidad (time-stretch) y codificación WAV/PCM."""

    def encode_wav(self, waveform: RawWaveform, speed: float = 1.0) -> tuple[bytes, float]:
        """Codifica `waveform` en WAV aplicando `speed` sin alterar el tono."""
        ...

    def normalize_reference_wav(self, raw_audio_bytes: bytes) -> bytes:
        """Convierte/normaliza un audio subido o grabado a WAV mono limpio para clonación."""
        ...
