"""Tests de gestión de voces, auto-detección universal de hardware, tooltips flotantes y cero emojis."""

from __future__ import annotations

import asyncio
import io
import re
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from voice_server.adapters.inbound.ui.param_help import PARAM_HELP, render_param_label
from voice_server.adapters.outbound.audio.wav_codec import SoundFileWavCodec
from voice_server.adapters.outbound.storage.fs_voices import FileSystemVoiceRepository
from voice_server.adapters.outbound.storage.json_settings import JsonSettingsRepository
from voice_server.adapters.outbound.tts.fake_engine import FakeTtsAdapter
from voice_server.application.manage_settings import ManageSettingsUseCase
from voice_server.application.voice_catalog import VoiceCatalogUseCase
from voice_server.domain.exceptions import InvalidParameterError
from voice_server.domain.models import (
    MODEL_0_6B,
    MODEL_1_7B,
    DetectedHardware,
    recommend_for_hardware,
)

# Rango Unicode de pictogramas y emojis decorativos prohibidos en la UI
EMOJI_RE = re.compile(
    r"[\U0001F300-\U0001FAFF\u2600-\u27BF]"
)


class StubHardwareProbe:
    def __init__(self, hw: DetectedHardware) -> None:
        self._hw = hw

    def detect(self) -> DetectedHardware:
        return self._hw


def _stereo_wav_bytes(duration_s: float = 2.5, sr: int = 44100) -> bytes:
    n = int(sr * duration_s)
    t = np.linspace(0.0, duration_s, n, endpoint=False, dtype=np.float32)
    left = 0.25 * np.sin(2.0 * np.pi * 300.0 * t)
    right = 0.25 * np.cos(2.0 * np.pi * 300.0 * t)
    stereo = np.stack([left, right], axis=1)
    buf = io.BytesIO()
    sf.write(buf, stereo, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_hardware_autodetection_adapts_across_gpu_tiers_and_cpu(tmp_path: Path) -> None:
    # 1. GPU moderna de 8 GB -> 0.6B + bfloat16
    hw_8gb = DetectedHardware(
        accelerator="cuda",
        device_id="cuda:0",
        device_name="NVIDIA GeForce RTX 4070 Laptop GPU",
        vram_total_mb=8188.0,
        system_ram_gb=31.4,
        compute_capability=(8, 9),
    )
    rec_8 = recommend_for_hardware(hw_8gb)
    assert rec_8.model_id == MODEL_0_6B
    assert rec_8.dtype == "bfloat16"

    # 2. GPU de 16 GB -> 1.7B + bfloat16
    hw_16gb = DetectedHardware(
        accelerator="cuda",
        device_id="cuda:0",
        device_name="NVIDIA GeForce RTX 4080",
        vram_total_mb=16384.0,
        system_ram_gb=32.0,
        compute_capability=(8, 9),
    )
    rec_16 = recommend_for_hardware(hw_16gb)
    assert rec_16.model_id == MODEL_1_7B
    assert rec_16.dtype == "bfloat16"

    # 3. GPU Turing (Compute 7.5 sin bfloat16 nativo) -> float16 automático
    hw_turing = DetectedHardware(
        accelerator="cuda",
        device_id="cuda:0",
        device_name="NVIDIA GeForce RTX 2060",
        vram_total_mb=6144.0,
        system_ram_gb=16.0,
        compute_capability=(7, 5),
    )
    rec_turing = recommend_for_hardware(hw_turing)
    assert rec_turing.model_id == MODEL_0_6B
    assert rec_turing.dtype == "float16"

    # 4. Equipo solo CPU -> 0.6B + float32 en cpu
    hw_cpu = DetectedHardware(
        accelerator="cpu",
        device_id="cpu",
        device_name="Generic x86_64 CPU",
        vram_total_mb=0.0,
        system_ram_gb=16.0,
        compute_capability=None,
    )
    rec_cpu = recommend_for_hardware(hw_cpu)
    assert rec_cpu.device == "cpu"
    assert rec_cpu.dtype == "float32"

    # Verificar que ManageSettingsUseCase aplica el hardware detectado en modo auto
    repo = JsonSettingsRepository(tmp_path / "runtime_settings.json")
    uc = ManageSettingsUseCase(repo, FakeTtsAdapter(), asyncio.Lock(), StubHardwareProbe(hw_16gb))
    assert uc.current.hardware_mode == "auto"
    assert uc.current.model_id == MODEL_1_7B


def test_voice_registration_normalizes_stereo_and_blocks_invalid_inputs(tmp_path: Path) -> None:
    voice_repo = FileSystemVoiceRepository(tmp_path / "voices")
    settings_repo = JsonSettingsRepository(tmp_path / "settings.json")
    codec = SoundFileWavCodec()
    engine = FakeTtsAdapter()
    lock = asyncio.Lock()
    hw = DetectedHardware("cuda", "cuda:0", "RTX Test", 8192.0, 16.0, (8, 6))

    settings_uc = ManageSettingsUseCase(settings_repo, engine, lock, StubHardwareProbe(hw))
    voices_uc = VoiceCatalogUseCase(voice_repo, codec, engine, settings_uc, lock)

    profile = asyncio.run(
        voices_uc.register_voice(
            voice_id="pareja_seiyuu",
            raw_audio_bytes=_stereo_wav_bytes(),
            transcript="Hola, hoy vamos a probar una voz limpia.",
            warm_immediately=True,
        )
    )
    assert profile.id == "pareja_seiyuu"
    assert profile.has_transcript is True
    assert settings_uc.current.default_voice == "pareja_seiyuu"

    saved_audio, _ = sf.read(profile.audio_path, dtype="float32", always_2d=True)
    assert saved_audio.shape[1] == 1

    with pytest.raises(InvalidParameterError):
        asyncio.run(
            voices_uc.register_voice(
                voice_id="../escape",
                raw_audio_bytes=_stereo_wav_bytes(),
                transcript="malicioso",
            )
        )

    silent_buf = io.BytesIO()
    sf.write(silent_buf, np.zeros(44100 * 3, dtype=np.float32), 44100, format="WAV", subtype="PCM_16")
    with pytest.raises(InvalidParameterError, match="silencio"):
        asyncio.run(
            voices_uc.register_voice(
                voice_id="voz_muda",
                raw_audio_bytes=silent_buf.getvalue(),
                transcript="hola",
            )
        )


def test_hover_tooltips_are_not_buttons_and_ui_contains_zero_emojis() -> None:
    assert len(PARAM_HELP) >= 19
    for key, spec in PARAM_HELP.items():
        assert spec.title.strip()
        assert spec.what_it_does.strip()
        assert spec.exact_config.strip()
        assert spec.what_to_expect.strip()

        rendered = render_param_label(key)
        # No debe usar <button> ni <details>/<summary> clicables: debe ser tooltip flotante CSS
        assert "<button" not in rendered
        assert "<details" not in rendered
        assert 'class="mvs-floating-tooltip"' in rendered
        assert 'role="tooltip"' in rendered
        assert "Qué hace:" in rendered
        assert "Qué configura:" in rendered
        assert "Qué esperar:" in rendered
        assert not EMOJI_RE.search(rendered), f"Emoji detectado en tooltip {key}"

    ui_dir = Path(__file__).resolve().parents[1] / "src" / "voice_server" / "adapters" / "inbound" / "ui"
    for py_file in ui_dir.glob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        match = EMOJI_RE.search(content)
        assert match is None, f"Emoji no permitido {match.group(0)!r} encontrado en {py_file.name}"
