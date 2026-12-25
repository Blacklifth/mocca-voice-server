"""DTOs Pydantic compatibles con el contrato `/v1/audio/speech` de OpenAI y Mocca."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SpeechCreateRequest(BaseModel):
    """Esquema exacto enviado por el SDK `openai` de Mocca (`localApiEngine.ts`)."""

    model_config = ConfigDict(extra="allow")

    model: str = Field(default="qwen3-tts", description="Identificador del modelo.")
    voice: str = Field(default="default", description="ID de la voz en voices/ (ej. mocca_seiyuu).")
    input: str = Field(..., description="Texto a sintetizar.")
    response_format: Literal["wav", "pcm", "mp3", "opus", "aac", "flac"] = Field(
        default="wav",
        description="Formato de salida (Mocca solicita siempre 'wav').",
    )
    speed: float = Field(default=1.0, ge=0.25, le=4.0, description="Multiplicador de velocidad.")
    # Campos opcionales extendidos (Kokoro-FastAPI envía `lang_code`; otros clientes `language`)
    lang_code: str | None = Field(default=None)
    language: str | None = Field(default=None)


class VoiceItemDto(BaseModel):
    id: str
    has_transcript: bool
    transcript_preview: str


class VoicesListResponse(BaseModel):
    voices: list[VoiceItemDto]
    default_voice: str


class HealthResponse(BaseModel):
    status: str
    engine: str
    loaded: bool
    model_id: str
    device: str
    dtype: str
    gpu_name: str
    vram_allocated_mb: float
    vram_total_mb: float
    voices_count: int
    cached_voices: list[str]
