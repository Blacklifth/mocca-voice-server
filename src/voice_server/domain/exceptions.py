"""Excepciones puras del dominio de síntesis de voz."""


class DomainError(Exception):
    """Base de todos los errores de negocio del servidor de voz."""

    code: str = "domain_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class EmptyTextError(DomainError):
    """El texto a sintetizar está vacío o solo contiene espacios."""

    code = "empty_text"


class InvalidParameterError(DomainError):
    """Un parámetro de voz o configuración está fuera de rango o es inválido."""

    code = "invalid_parameter"


class VoiceNotFoundError(DomainError):
    """El perfil de voz solicitado no existe en el catálogo local."""

    code = "voice_not_found"


class NoVoicesConfiguredError(DomainError):
    """Aún no se ha registrado ninguna muestra .wav en voices/."""

    code = "no_voices_configured"


class EngineExecutionError(DomainError):
    """Fallo durante la carga o inferencia del motor TTS."""

    code = "engine_error"
