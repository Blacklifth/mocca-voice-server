"""Tests de contrato HTTP exacto con `localApiEngine.ts` de Mocca, CORS/PNA y WSOLA."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from voice_server.adapters.outbound.tts.fake_engine import FakeTtsAdapter
from voice_server.bootstrap_config import BootstrapConfig
from voice_server.main import create_app


def _make_sample_wav_bytes(duration_s: float = 3.0, sr: int = 24000) -> bytes:
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    wave = 0.4 * np.sin(2.0 * np.pi * 220.0 * t)
    buf = io.BytesIO()
    sf.write(buf, wave, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@pytest.fixture()
def app_ctx(tmp_path: Path):
    voices_dir = tmp_path / "voices"
    data_dir = tmp_path / "data"
    voices_dir.mkdir()
    data_dir.mkdir()

    # Sembramos una voz estilo seiyuu de prueba
    (voices_dir / "mocca_seiyuu.wav").write_bytes(_make_sample_wav_bytes())
    (voices_dir / "mocca_seiyuu.txt").write_text(
        "¡Hola! Soy Mocca, lista para ayudarte.", encoding="utf-8"
    )

    cfg = BootstrapConfig(
        engine_mode="fake",
        voices_dir=voices_dir,
        data_dir=data_dir,
    )
    fake_engine = FakeTtsAdapter()
    app = create_app(bootstrap=cfg, engine_override=fake_engine, mount_ui=False)
    with TestClient(app) as client:
        yield client, fake_engine, voices_dir


def test_mocca_openai_speech_contract_and_lang_alias(app_ctx) -> None:
    client, fake_engine, _ = app_ctx

    # Payload idéntico al que envía `localApiEngine.ts` en Mocca
    resp = client.post(
        "/v1/audio/speech",
        headers={
            "Authorization": "Bearer local",
            "x-stainless-lang": "js",
        },
        json={
            "model": "qwen3-tts",
            "voice": "mocca_seiyuu",
            "input": "¡Hola! Esta es una respuesta de prueba en español.",
            "response_format": "wav",
            "speed": 1.2,
            "lang_code": "e",  # Código corto de Kokoro en el placeholder de Mocca
        },
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/wav"
    assert resp.headers["x-voice-id"] == "mocca_seiyuu"

    # Verificar que el WAV devuelto es válido y decodificable
    audio, sr = sf.read(io.BytesIO(resp.content), dtype="float32")
    assert sr == 24000
    assert audio.size > 1000

    # Verificar que 'e' fue normalizado a 'Spanish' para Qwen3-TTS
    assert fake_engine.last_call is not None
    _, used_voice, params = fake_engine.last_call
    assert used_voice == "mocca_seiyuu"
    assert params.language == "Spanish"
    assert params.speed == pytest.approx(1.2)


def test_wsola_speed_scales_duration_without_changing_sample_rate(app_ctx) -> None:
    client, _, _ = app_ctx
    sentence = "Una oración suficientemente larga para medir el cambio de duración con WSOLA."

    normal = client.post(
        "/v1/audio/speech",
        json={"model": "qwen3-tts", "voice": "mocca_seiyuu", "input": sentence, "speed": 1.0},
    )
    faster = client.post(
        "/v1/audio/speech",
        json={"model": "qwen3-tts", "voice": "mocca_seiyuu", "input": sentence, "speed": 1.3},
    )

    wav_norm, sr_norm = sf.read(io.BytesIO(normal.content), dtype="float32")
    wav_fast, sr_fast = sf.read(io.BytesIO(faster.content), dtype="float32")

    assert sr_norm == sr_fast == 24000
    assert wav_fast.size < wav_norm.size


def test_cors_and_private_network_access_preflight(app_ctx) -> None:
    client, _, _ = app_ctx
    resp = client.options(
        "/v1/audio/speech",
        headers={
            "Origin": "https://mocca.app",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type,x-stainless-os",
            "Access-Control-Request-Private-Network": "true",
        },
    )
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "*"
    assert resp.headers.get("access-control-allow-private-network") == "true"


def test_fallback_to_default_voice_when_mocca_sends_kokoro_placeholder(app_ctx) -> None:
    client, _, _ = app_ctx
    # Si el usuario dejó "ef_dora" en Mocca, el fallback activo usa mocca_seiyuu sin fallar
    resp = client.post(
        "/v1/audio/speech",
        json={"model": "qwen3-tts", "voice": "ef_dora", "input": "Probando conexión."},
    )
    assert resp.status_code == 200
    assert resp.headers["x-voice-id"] == "mocca_seiyuu"


def test_openai_error_format_when_no_voices_exist(tmp_path: Path) -> None:
    cfg = BootstrapConfig(
        engine_mode="fake",
        voices_dir=tmp_path / "empty_voices",
        data_dir=tmp_path / "data",
    )
    app = create_app(bootstrap=cfg, mount_ui=False)
    with TestClient(app) as client:
        resp = client.post(
            "/v1/audio/speech",
            json={"model": "qwen3-tts", "voice": "mocca_seiyuu", "input": "Hola"},
        )
        assert resp.status_code == 404
        body = resp.json()
        assert body["error"]["code"] == "no_voices_configured"
        assert body["error"]["type"] == "not_found_error"


def test_gradio_studio_ui_mounts_and_renders_cleanly(tmp_path: Path) -> None:
    cfg = BootstrapConfig(
        engine_mode="fake",
        voices_dir=tmp_path / "voices",
        data_dir=tmp_path / "data",
    )
    app = create_app(bootstrap=cfg, mount_ui=True)
    with TestClient(app) as client:
        resp = client.get("/ui/")
        assert resp.status_code == 200


def test_table_divider_or_emoji_only_returns_brief_silent_wav_without_gpu_or_400(app_ctx) -> None:
    client, fake_engine, _ = app_ctx
    fake_engine.last_call = None

    # Mocca envía ":--- :---: :---:" cuando `speechText.ts` quita los pipes de una tabla Markdown.
    # Debe responder 200 OK con un WAV válido (~30 ms de silencio) sin invocar al motor GPU,
    # evitando que Mocca reciba HTTP 400 y caiga en fallback a WebSpeechEngine.
    for unpronounceable in (":--- :---: :---:", "| :--- | ---: |", "🫠", "┌──────┐"):
        resp = client.post(
            "/v1/audio/speech",
            json={"model": "qwen3-tts", "voice": "mocca_seiyuu", "input": unpronounceable},
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "audio/wav"
        audio, sr = sf.read(io.BytesIO(resp.content), dtype="float32")
        assert sr == 24000
        assert audio.size == int(24000 * 0.03)
        assert float(np.max(np.abs(audio))) == 0.0

    # El motor TTS no debe haberse ejecutado ni una sola vez para fragmentos simbólicos
    assert fake_engine.last_call is None

    # En cambio, un payload realmente vacío ("   ") sí sigue rechazándose con HTTP 400
    empty_resp = client.post(
        "/v1/audio/speech",
        json={"model": "qwen3-tts", "voice": "mocca_seiyuu", "input": "   "},
    )
    assert empty_resp.status_code == 400
    assert empty_resp.json()["error"]["code"] == "empty_text"


