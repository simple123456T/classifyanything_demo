"""FastAPI middleware for RequestID tracing, optional API Key authentication, and structlog context."""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable

import structlog
from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

PUBLIC_PATH_PREFIXES = (
    "/healthz",
    "/readyz",
    "/metrics",
    "/docs",
    "/redoc",
    "/openapi.json",
    "/ui",
    "/demo-images",
)


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Injects X-Request-Id and optional API Key verification."""

    def __init__(self, app, api_key: str = "") -> None:
        super().__init__(app)
        self.api_key = api_key.strip()

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        req_id = request.headers.get("X-Request-Id") or f"req_{uuid.uuid4().hex[:12]}"
        request.state.request_id = req_id

        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(
            request_id=req_id,
            method=request.method,
            path=request.url.path,
        )

        # Optional API Key guard on protected API routes
        if self.api_key and request.url.path != "/" and not any(
            request.url.path.startswith(p) for p in PUBLIC_PATH_PREFIXES
        ):
            provided = request.headers.get("X-API-Key", "")
            if not provided:
                auth_hdr = request.headers.get("Authorization", "")
                if auth_hdr.lower().startswith("bearer "):
                    provided = auth_hdr[7:].strip()
            if provided != self.api_key:
                return JSONResponse(
                    status_code=401,
                    content={
                        "error_code": "ERR_UNAUTHORIZED",
                        "message": "Invalid or missing API key",
                        "request_id": req_id,
                    },
                    headers={"X-Request-Id": req_id},
                )

        response = await call_next(request)
        response.headers["X-Request-Id"] = req_id
        return response
