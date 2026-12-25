"""Rutas HTTP compatibles con OpenAI (`/v1/audio/speech`, `/v1/audio/voices`, `/v1/models`)."""

from __future__ import annotations

from fastapi import APIRouter, Response
from fastapi.responses import RedirectResponse

from voice_server.adapters.inbound.http.schemas import (
    HealthResponse,
    SpeechCreateRequest,
    VoiceItemDto,
    VoicesListResponse,
)
from voice_server.application.manage_settings import ManageSettingsUseCase
from voice_server.application.synthesize_speech import SynthesizeCommand, SynthesizeSpeechUseCase
from voice_server.application.voice_catalog import VoiceCatalogUseCase


def build_api_router(
    synthesize_uc: SynthesizeSpeechUseCase,
    voices_uc: VoiceCatalogUseCase,
    settings_uc: ManageSettingsUseCase,
) -> APIRouter:
    router = APIRouter()

    @router.get("/", include_in_schema=False)
    async def root_redirect() -> RedirectResponse:
        return RedirectResponse(url="/ui")

    @router.get("/health", response_model=HealthResponse, tags=["system"])
    async def health() -> HealthResponse:
        st = settings_uc.engine_status()
        voices = voices_uc.list_voices()
        return HealthResponse(
            status="ok",
            engine=st.engine_name,
            loaded=st.loaded,
            model_id=st.model_id,
            device=st.device,
            dtype=st.dtype,
            gpu_name=st.gpu_name,
            vram_allocated_mb=st.vram_allocated_mb,
            vram_total_mb=st.vram_total_mb,
            voices_count=len(voices),
            cached_voices=list(st.cached_voices),
        )

    @router.get("/v1/models", tags=["openai"])
    async def list_models() -> dict:
        cfg = settings_uc.current
        return {
            "object": "list",
            "data": [
                {
                    "id": "qwen3-tts",
                    "object": "model",
                    "owned_by": "local-qwen3-tts",
                    "active_checkpoint": cfg.model_id,
                }
            ],
        }

    @router.get("/v1/audio/voices", response_model=VoicesListResponse, tags=["voices"])
    @router.get("/v1/voices", response_model=VoicesListResponse, include_in_schema=False)
    async def list_voices() -> VoicesListResponse:
        voices = voices_uc.list_voices()
        items = [
            VoiceItemDto(
                id=v.id,
                has_transcript=v.has_transcript,
                transcript_preview=(v.transcript[:80] + "…") if len(v.transcript) > 80 else v.transcript,
            )
            for v in voices
        ]
        return VoicesListResponse(
            voices=items,
            default_voice=settings_uc.current.default_voice,
        )

    @router.post("/v1/audio/voices/reload", response_model=VoicesListResponse, tags=["voices"])
    async def reload_voices() -> VoicesListResponse:
        voices = await voices_uc.reload_and_warm_all()
        items = [
            VoiceItemDto(
                id=v.id,
                has_transcript=v.has_transcript,
                transcript_preview=(v.transcript[:80] + "…") if len(v.transcript) > 80 else v.transcript,
            )
            for v in voices
        ]
        return VoicesListResponse(
            voices=items,
            default_voice=settings_uc.current.default_voice,
        )

    @router.post("/v1/audio/speech", tags=["openai"])
    async def create_speech(body: SpeechCreateRequest) -> Response:
        lang = body.language or body.lang_code
        result = await synthesize_uc.execute(
            SynthesizeCommand(
                text=body.input,
                voice_id=body.voice,
                speed_multiplier=body.speed,
                language_override=lang,
            )
        )
        return Response(
            content=result.wav_bytes,
            media_type="audio/wav",
            headers={
                "X-Voice-Id": result.voice_id,
                "X-Elapsed-Ms": str(result.elapsed_ms),
                "X-Audio-Duration": f"{result.duration_seconds:.3f}",
            },
        )

    return router
