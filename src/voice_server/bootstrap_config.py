"""Configuración mínima de arranque (red y rutas locales).

Los parámetros del modelo TTS y de generación NO viven aquí para que el usuario
no tenga que editar variables de entorno: viven en `RuntimeSettings` (dominio)
y se ajustan en vivo desde el Estudio Gradio persistiendo en `data/runtime_settings.json`.
"""

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class BootstrapConfig(BaseSettings):
    """Variables de arranque del proceso HTTP."""

    model_config = SettingsConfigDict(
        env_prefix="MOCCA_TTS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = "127.0.0.1"
    port: int = 8880
    engine_mode: Literal["qwen", "fake"] = "qwen"
    voices_dir: Path = Path("./voices")
    data_dir: Path = Path("./data")

    @property
    def settings_file(self) -> Path:
        return self.data_dir / "runtime_settings.json"
