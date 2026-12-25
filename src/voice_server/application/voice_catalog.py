"""Caso de uso: catálogo de voces clonables (listar, registrar, borrar y pre-calentar)."""

from __future__ import annotations

import asyncio
import logging

from voice_server.application.manage_settings import ManageSettingsUseCase
from voice_server.domain.exceptions import EmptyTextError, VoiceNotFoundError
from voice_server.domain.models import VoiceProfile, validate_voice_id
from voice_server.domain.ports import AudioCodecPort, TtsEnginePort, VoiceRepositoryPort

logger = logging.getLogger(__name__)


class VoiceCatalogUseCase:
    """Gestiona los perfiles de voz en disco y sincroniza la caché acústica del motor."""

    def __init__(
        self,
        voice_repo: VoiceRepositoryPort,
        audio_codec: AudioCodecPort,
        engine: TtsEnginePort,
        settings_use_case: ManageSettingsUseCase,
        gpu_lock: asyncio.Lock,
    ) -> None:
        self._repo = voice_repo
        self._codec = audio_codec
        self._engine = engine
        self._settings = settings_use_case
        self._gpu_lock = gpu_lock

    def list_voices(self) -> list[VoiceProfile]:
        return self._repo.list_voices()

    def get_voice(self, voice_id: str) -> VoiceProfile:
        cleaned = validate_voice_id(voice_id)
        profile = self._repo.get_voice(cleaned)
        if profile is None:
            raise VoiceNotFoundError(f"La voz '{cleaned}' no existe en la carpeta voices/.")
        return profile

    async def register_voice(
        self,
        voice_id: str,
        raw_audio_bytes: bytes,
        transcript: str,
        warm_immediately: bool = False,
    ) -> VoiceProfile:
        """Normaliza un audio subido/grabado, lo guarda en `voices/` e invalida caché previa."""
        cleaned_id = validate_voice_id(voice_id)
        if not raw_audio_bytes:
            raise EmptyTextError("Debes subir o grabar un archivo de audio de referencia.")

        normalized_wav = await asyncio.to_thread(
            self._codec.normalize_reference_wav,
            raw_audio_bytes,
        )
        profile = await asyncio.to_thread(
            self._repo.save_voice,
            cleaned_id,
            normalized_wav,
            transcript.strip(),
        )
        self._engine.invalidate_voice(cleaned_id)

        # Si aún no había voz por defecto configurada, la asignamos automáticamente
        current = self._settings.current
        if not current.default_voice:
            from dataclasses import replace

            await self._settings.update_generation_settings(
                replace(current, default_voice=profile.id)
            )

        if warm_immediately and self._engine.status().loaded:
            async with self._gpu_lock:
                await asyncio.to_thread(
                    self._engine.warm_voice,
                    profile,
                    self._settings.current.x_vector_only_mode,
                )
        logger.info("Voz '%s' guardada en %s", profile.id, profile.audio_path)
        return profile

    async def remove_voice(self, voice_id: str) -> None:
        cleaned_id = validate_voice_id(voice_id)
        deleted = await asyncio.to_thread(self._repo.delete_voice, cleaned_id)
        if not deleted:
            raise VoiceNotFoundError(f"La voz '{cleaned_id}' no existe.")
        self._engine.invalidate_voice(cleaned_id)

    async def reload_and_warm_all(self) -> list[VoiceProfile]:
        """Re-escanea `voices/` y, si el motor ya está en VRAM, pre-calcula las huellas."""
        voices = await asyncio.to_thread(self._repo.list_voices)
        if self._engine.status().loaded:
            x_vec = self._settings.current.x_vector_only_mode
            async with self._gpu_lock:
                for voice in voices:
                    await asyncio.to_thread(self._engine.warm_voice, voice, x_vec)
        return voices
