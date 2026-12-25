"""Composition Root: ensambla Puertos, Casos de Uso, API OpenAI y Estudio Gradio."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

import gradio as gr
import uvicorn
from fastapi import FastAPI

from voice_server.adapters.inbound.http.errors import register_error_handlers
from voice_server.adapters.inbound.http.middleware import register_http_middlewares
from voice_server.adapters.inbound.http.routes import build_api_router
from voice_server.adapters.inbound.ui.gradio_studio import build_gradio_studio
from voice_server.adapters.outbound.audio.wav_codec import SoundFileWavCodec
from voice_server.adapters.outbound.storage.fs_voices import FileSystemVoiceRepository
from voice_server.adapters.outbound.storage.json_settings import JsonSettingsRepository
from voice_server.adapters.outbound.system.hardware_probe import SystemHardwareProbe
from voice_server.adapters.outbound.tts.fake_engine import FakeTtsAdapter
from voice_server.adapters.outbound.tts.qwen_engine import QwenTtsAdapter
from voice_server.application.manage_settings import ManageSettingsUseCase
from voice_server.application.synthesize_speech import SynthesizeCommand, SynthesizeSpeechUseCase
from voice_server.application.voice_catalog import VoiceCatalogUseCase
from voice_server.bootstrap_config import BootstrapConfig
from voice_server.domain.ports import HardwareProbePort, TtsEnginePort

__all__ = ["SynthesizeCommand", "create_app", "main"]


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )


def create_app(
    bootstrap: BootstrapConfig | None = None,
    engine_override: TtsEnginePort | None = None,
    hardware_probe_override: HardwareProbePort | None = None,
    mount_ui: bool = True,
) -> FastAPI:
    """Construye la aplicación FastAPI + Gradio compartiendo motor, auto-detección y GPU Lock."""
    _configure_logging()
    cfg = bootstrap or BootstrapConfig()
    logger = logging.getLogger(__name__)

    # 1. Adaptadores de salida (Storage, Audio, Hardware Probe, Motor TTS)
    settings_repo = JsonSettingsRepository(cfg.settings_file)
    voice_repo = FileSystemVoiceRepository(cfg.voices_dir)
    audio_codec = SoundFileWavCodec()
    hardware_probe = hardware_probe_override or SystemHardwareProbe()

    if engine_override is not None:
        engine: TtsEnginePort = engine_override
    elif cfg.engine_mode == "fake":
        engine = FakeTtsAdapter()
    else:
        engine = QwenTtsAdapter()

    # 2. Semáforo único de GPU compartido entre API HTTP y Estudio Gradio
    gpu_lock = asyncio.Lock()

    # 3. Casos de uso (Capa de Aplicación)
    settings_uc = ManageSettingsUseCase(
        settings_repo=settings_repo,
        engine=engine,
        gpu_lock=gpu_lock,
        hardware_probe=hardware_probe,
    )
    voices_uc = VoiceCatalogUseCase(
        voice_repo=voice_repo,
        audio_codec=audio_codec,
        engine=engine,
        settings_use_case=settings_uc,
        gpu_lock=gpu_lock,
    )
    synthesize_uc = SynthesizeSpeechUseCase(
        engine=engine,
        voice_repo=voice_repo,
        audio_codec=audio_codec,
        settings_use_case=settings_uc,
        gpu_lock=gpu_lock,
    )

    display_host = "localhost" if cfg.host in ("127.0.0.1", "0.0.0.0") else cfg.host
    endpoint_url = f"http://{display_host}:{cfg.port}/v1"

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        st = await settings_uc.startup()
        if st.loaded:
            await voices_uc.reload_and_warm_all()
        logger.info(
            "Mocca Voice Server listo -> UI: http://%s:%d/ui | OpenAI API: %s",
            display_host,
            cfg.port,
            endpoint_url,
        )
        yield
        await settings_uc.unload_model_now()

    # 4. Adaptadores de entrada (FastAPI + Gradio)
    app = FastAPI(
        title="Mocca Voice Server",
        description="Servidor TTS local con clonación de voz (Qwen3-TTS) compatible con OpenAI y Mocca.",
        version="0.1.0",
        lifespan=lifespan,
    )
    register_http_middlewares(app)
    register_error_handlers(app)
    app.include_router(build_api_router(synthesize_uc, voices_uc, settings_uc))

    if mount_ui:
        studio = build_gradio_studio(
            synthesize_uc=synthesize_uc,
            voices_uc=voices_uc,
            settings_uc=settings_uc,
            endpoint_url=endpoint_url,
        )
        app = gr.mount_gradio_app(app, studio, path="/ui")

    return app


def main() -> None:
    cfg = BootstrapConfig()
    uvicorn.run(
        "voice_server.main:create_app",
        factory=True,
        host=cfg.host,
        port=cfg.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
