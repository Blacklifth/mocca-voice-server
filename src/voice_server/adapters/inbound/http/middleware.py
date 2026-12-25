"""CORS + Private Network Access (PNA) para permitir llamadas desde Mocca (HTTP y HTTPS)."""

from __future__ import annotations

import inspect
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware


def register_http_middlewares(app: FastAPI) -> None:
    """Habilita CORS para el SDK `openai` en navegador y Private Network Access de Chromium."""
    cors_kwargs: dict[str, Any] = {
        "allow_origins": ["*"],
        "allow_credentials": False,
        "allow_methods": ["GET", "POST", "DELETE", "OPTIONS"],
        "allow_headers": ["*"],
        "expose_headers": ["X-Voice-Id", "X-Elapsed-Ms", "X-Audio-Duration"],
        "max_age": 86400,
    }
    # Starlette >= 1.0 exige allow_private_network=True para no rechazar preflights PNA con 400
    sig = inspect.signature(CORSMiddleware.__init__)
    if "allow_private_network" in sig.parameters:
        cors_kwargs["allow_private_network"] = True
    else:
        @app.middleware("http")
        async def private_network_access_fallback(request: Request, call_next) -> Response:
            response: Response = await call_next(request)
            if request.headers.get("access-control-request-private-network") == "true":
                response.headers["Access-Control-Allow-Private-Network"] = "true"
            return response

    app.add_middleware(CORSMiddleware, **cors_kwargs)
