"""Motor TTS sintético ultraliviano sin GPU (para tests automatizados y modo dry-run)."""

from __future__ import annotations

import numpy as np

from voice_server.domain.models import (
     SUPPORTED_LANGUAGES,
    EngineStatus,
    GenerationParams,
    RawWaveform,
    RuntimeSettings,
    VoiceProfile,
)


class FakeTtsAdapter:
    """Implementa `TtsEnginePort` generando una onda armónica suave en memoria (< 1 ms)."""

    def __init__(self, sample_rate: int = 24000) -> None:
        self._sr = sample_rate
        self._loaded = True
        self._settings = RuntimeSettings()
        self._cached_voices: set[str] = set()
        self.last_call: tuple[str, str, GenerationParams] | None = None

    def synthesize(
        self,
        text: str,
        voice: VoiceProfile,
        params: GenerationParams,
    ) -> RawWaveform:
        if not self._loaded:
            self._loaded = True
        self._cached_voices.add(voice.id)
        self.last_call = (text, voice.id, params)

        # Duración proporcional al texto (0.2s a 0.8s) para probar pipeline y lip-sync
        duration = min(0.8, max(0.2, len(text) * 0.015))
        n = int(self._sr * duration)
        t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)

        # Tono cálido con envolvente suave para que el AnalyserNode de Mocca mueva la boca
        f0 = 260.0 if "seiyuu" in voice.id.lower() else 180.0
        envelope = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.minimum(1.0, t / 0.05)))
        wave = (
            0.35 * np.sin(2.0 * np.pi * f0 * t)
            + 0.15 * np.sin(2.0 * np.pi * (2.0 * f0) * t)
        ).astype(np.float32) * envelope.astype(np.float32)

        return RawWaveform(pcm_f32_le=wave.astype("<f4").tobytes(), sample_rate=self._sr)

    def warm_voice(self, voice: VoiceProfile, x_vector_only_mode: bool) -> None:
        _ = x_vector_only_mode
        self._cached_voices.add(voice.id)

    def invalidate_voice(self, voice_id: str) -> None:
        self._cached_voices.discard(voice_id)

    def configure_and_load(self, settings: RuntimeSettings, preload: bool = True) -> EngineStatus:
        self._settings = settings
        self._loaded = preload
        if not preload:
            self._cached_voices.clear()
        return self.status()

    def unload(self) -> EngineStatus:
        self._loaded = False
        self._cached_voices.clear()
        return self.status()

    def status(self) -> EngineStatus:
        return EngineStatus(
            loaded=self._loaded,
            engine_name="fake",
            model_id=self._settings.model_id,
            device=self._settings.device,
            dtype=self._settings.dtype,
            attn_implementation=self._settings.attn_implementation,
            gpu_name="Fake Virtual Device (Testing)",
            vram_allocated_mb=64.0 if self._loaded else 0.0,
            vram_reserved_mb=64.0 if self._loaded else 0.0,
            vram_total_mb=8188.0,
            cached_voices=tuple(sorted(self._cached_voices)),
            supported_languages=SUPPORTED_LANGUAGES,
        )
