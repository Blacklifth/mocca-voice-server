"""Traducción de excepciones de dominio al formato JSON de error estándar de OpenAI."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from voice_server.domain.exceptions import (
    DomainError,
    EmptyTextError,
    EngineExecutionError,
    InvalidParameterError,
    NoVoicesConfiguredError,
    VoiceNotFoundError,
)


def _openai_error_payload(message: str, error_type: str, code: str) -> dict:
    return {
        "error": {
            "message": message,
            "type": error_type,
            "param": None,
            "code": code,
        }
    }


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(DomainError)
    async def handle_domain_error(_request: Request, exc: DomainError) -> JSONResponse:
        if isinstance(exc, (EmptyTextError, InvalidParameterError)):
            status = 400
            err_type = "invalid_request_error"
        elif isinstance(exc, (VoiceNotFoundError, NoVoicesConfiguredError)):
            status = 404
            err_type = "not_found_error"
        elif isinstance(exc, EngineExecutionError):
            status = 503
            err_type = "server_error"
        else:
            status = 400
            err_type = "invalid_request_error"

        return JSONResponse(
            status_code=status,
            content=_openai_error_payload(exc.message, err_type, exc.code),
        )
