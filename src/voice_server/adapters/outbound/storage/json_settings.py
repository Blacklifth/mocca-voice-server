"""Persistencia local en JSON para RuntimeSettings (sin tocar variables de entorno)."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from voice_server.domain.models import RuntimeSettings

logger = logging.getLogger(__name__)


class JsonSettingsRepository:
    """Lee y escribe `data/runtime_settings.json` de forma atómica."""

    def __init__(self, file_path: Path) -> None:
        self._path = file_path

    def load(self) -> RuntimeSettings:
        if not self._path.exists():
            return RuntimeSettings()
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise TypeError("El archivo de configuración no contiene un objeto JSON.")
            return RuntimeSettings.from_dict(raw)
        except (OSError, ValueError, TypeError) as exc:
            logger.warning(
                "No se pudo leer %s (%s). Usando configuración automática según hardware detectado.",
                self._path,
                exc,
            )
            return RuntimeSettings()

    def save(self, settings: RuntimeSettings) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._path.with_suffix(".json.tmp")
        payload = json.dumps(settings.validated().to_dict(), indent=2, ensure_ascii=False)
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(tmp_path, self._path)
