"""Test de concurrencia: garantiza que el prefetch de Mocca nunca colisiona en la GPU."""

from __future__ import annotations

import asyncio
import io
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from voice_server.adapters.outbound.audio.wav_codec import SoundFileWavCodec
from voice_server.adapters.outbound.storage.fs_voices import FileSystemVoiceRepository
from voice_server.adapters.outbound.storage.json_settings import JsonSettingsRepository
from voice_server.adapters.outbound.tts.fake_engine import FakeTtsAdapter
from voice_server.application.manage_settings import ManageSettingsUseCase
from voice_server.application.synthesize_speech import SynthesizeCommand, SynthesizeSpeechUseCase
from voice_server.domain.models import DetectedHardware, GenerationParams, RawWaveform, VoiceProfile


class _StubProbe:
    def detect(self) -> DetectedHardware:
        return DetectedHardware("cuda", "cuda:0", "Test GPU", 8192.0, 16.0, (8, 9))


class SlowInstrumentedEngine(FakeTtsAdapter):
    """Simula latencia de GPU y mide cuántos hilos entran simultáneamente a synthesize()."""

    def __init__(self) -> None:
        super().__init__()
        self._counter_lock = threading.Lock()
        self.active = 0
        self.max_active = 0

    def synthesize(
        self,
        text: str,
        voice: VoiceProfile,
        params: GenerationParams,
    ) -> RawWaveform:
        with self._counter_lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(0.06)
            return super().synthesize(text, voice, params)
        finally:
            with self._counter_lock:
                self.active -= 1


def test_gpu_lock_serializes_concurrent_prefetch_requests(tmp_path: Path) -> None:
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()
    t = np.linspace(0.0, 2.0, 48000, endpoint=False, dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, 0.3 * np.sin(2.0 * np.pi * 220.0 * t), 24000, format="WAV", subtype="PCM_16")
    (voices_dir / "mocca_seiyuu.wav").write_bytes(buf.getvalue())

    engine = SlowInstrumentedEngine()
    voice_repo = FileSystemVoiceRepository(voices_dir)
    settings_repo = JsonSettingsRepository(tmp_path / "settings.json")
    codec = SoundFileWavCodec()
    gpu_lock = asyncio.Lock()

    settings_uc = ManageSettingsUseCase(settings_repo, engine, gpu_lock, _StubProbe())
    synth_uc = SynthesizeSpeechUseCase(engine, voice_repo, codec, settings_uc, gpu_lock)

    async def run_burst() -> None:
        await asyncio.gather(
            synth_uc.execute(SynthesizeCommand(text="Primera oración del stream.")),
            synth_uc.execute(SynthesizeCommand(text="Segunda oración en prefetch.")),
            synth_uc.execute(SynthesizeCommand(text="Tercera oración seguida.")),
        )

    asyncio.run(run_burst())
    assert engine.max_active == 1
