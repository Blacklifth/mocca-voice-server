"""Caso de uso: gestión en vivo de RuntimeSettings, auto-detección de hardware y control de VRAM."""

from __future__ import annotations

import asyncio
import logging

from voice_server.domain.models import (
    DetectedHardware,
    EngineStatus,
    HardwareRecommendation,
    RuntimeSettings,
    recommend_for_hardware,
)
from voice_server.domain.ports import HardwareProbePort, SettingsRepositoryPort, TtsEnginePort

logger = logging.getLogger(__name__)


class ManageSettingsUseCase:
    """Mantiene `RuntimeSettings` en memoria, adapta al equipo en modo `auto` y persiste cambios."""

    def __init__(
        self,
        settings_repo: SettingsRepositoryPort,
        engine: TtsEnginePort,
        gpu_lock: asyncio.Lock,
        hardware_probe: HardwareProbePort,
    ) -> None:
        self._repo = settings_repo
        self._engine = engine
        self._gpu_lock = gpu_lock
        self._probe = hardware_probe

        self._detected_hw: DetectedHardware = self._probe.detect()
        self._recommendation: HardwareRecommendation = recommend_for_hardware(self._detected_hw)

        loaded = self._repo.load().validated()
        if loaded.hardware_mode == "auto":
            loaded = loaded.with_recommendation(self._recommendation)
        self._current = loaded

    @property
    def current(self) -> RuntimeSettings:
        return self._current

    @property
    def detected_hardware(self) -> DetectedHardware:
        return self._detected_hw

    @property
    def recommendation(self) -> HardwareRecommendation:
        return self._recommendation

    async def startup(self) -> EngineStatus:
        """Inicializa el motor al arrancar el servidor respetando `preload_on_startup`."""
        logger.info(
            "Equipo detectado: %s (%s, RAM %.1f GB) -> Modo %s (%s en %s/%s)",
            self._detected_hw.device_name,
            self._detected_hw.architecture_summary,
            self._detected_hw.system_ram_gb,
            self._current.hardware_mode,
            self._current.model_id,
            self._current.device,
            self._current.dtype,
        )
        async with self._gpu_lock:
            return await asyncio.to_thread(
                self._engine.configure_and_load,
                self._current,
                self._current.preload_on_startup,
            )

    async def update_generation_settings(self, updated: RuntimeSettings) -> RuntimeSettings:
        """Guarda selectores y sliders en caliente; recarga motor solo si cambió el hardware."""
        candidate = updated.validated()
        if candidate.hardware_mode == "auto":
            candidate = candidate.with_recommendation(self._recommendation)

        reload_needed = self._current.requires_engine_reload(candidate)
        self._current = candidate
        await asyncio.to_thread(self._repo.save, candidate)

        if reload_needed:
            logger.info(
                "Cambio de configuración de motor (%s en %s/%s). Aplicando...",
                candidate.model_id,
                candidate.device,
                candidate.dtype,
            )
            async with self._gpu_lock:
                was_loaded = self._engine.status().loaded
                await asyncio.to_thread(
                    self._engine.configure_and_load,
                    candidate,
                    was_loaded,
                )
        return self._current

    async def set_hardware_mode(self, mode: str) -> tuple[RuntimeSettings, EngineStatus]:
        """Alterna entre modo `auto` (basado en el hardware detectado) y `manual`."""
        from dataclasses import replace

        if mode == "auto":
            next_settings = self._current.with_recommendation(self._recommendation)
        else:
            next_settings = replace(self._current, hardware_mode="manual").validated()

        reload_needed = self._current.requires_engine_reload(next_settings)
        self._current = next_settings
        await asyncio.to_thread(self._repo.save, next_settings)

        async with self._gpu_lock:
            was_loaded = self._engine.status().loaded
            if reload_needed:
                status = await asyncio.to_thread(
                    self._engine.configure_and_load,
                    next_settings,
                    was_loaded,
                )
            else:
                status = self._engine.status()
        return next_settings, status

    async def load_model_now(self) -> EngineStatus:
        """Carga explícitamente el modelo configurado en memoria."""
        async with self._gpu_lock:
            return await asyncio.to_thread(self._engine.configure_and_load, self._current, True)

    async def unload_model_now(self) -> EngineStatus:
        """Libera la VRAM de la GPU sin apagar el servidor HTTP."""
        async with self._gpu_lock:
            return await asyncio.to_thread(self._engine.unload)

    def engine_status(self) -> EngineStatus:
        return self._engine.status()
