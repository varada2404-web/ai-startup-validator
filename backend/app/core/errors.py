"""Structured API error responses and streaming-safe request-size guard."""

from __future__ import annotations

import os
from typing import Any

from fastapi import Request
from fastapi.exceptions import HTTPException, RequestValidationError
from fastapi.responses import JSONResponse

DEFAULT_MAX_REQUEST_BODY_BYTES = 65_536  # 64 KiB


def resolve_max_request_body_bytes() -> int:
    """Return configured max HTTP request body size in bytes (default 64 KiB)."""
    raw = os.getenv("MAX_REQUEST_BODY_BYTES", "").strip()
    if raw:
        try:
            parsed = int(raw)
            if parsed >= 1024:
                return parsed
        except ValueError:
            pass
    return DEFAULT_MAX_REQUEST_BODY_BYTES


class _BodyTooLargeError(Exception):
    """Internal sentinel raised by streaming receive wrapper when limit is exceeded."""


class RequestBodySizeLimitMiddleware:
    """Pure ASGI middleware rejecting oversized HTTP request bodies with HTTP 413.

    Checks Content-Length upfront and enforces a streaming byte counter for
    chunked/unknown-length bodies without buffering unbounded data in memory.
    """

    def __init__(self, app: Any, *, max_body_bytes: int | None = None) -> None:
        self.app = app
        self._max_body_bytes = (
            max_body_bytes if max_body_bytes is not None else resolve_max_request_body_bytes()
        )

    @staticmethod
    def _build_413_response(max_bytes: int) -> JSONResponse:
        return JSONResponse(
            status_code=413,
            content={
                "error": {
                    "code": "payload_too_large",
                    "message": (
                        f"Request body exceeds the maximum allowed size ({max_bytes:,} bytes)."
                    ),
                    "stage": "request",
                }
            },
        )

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or scope.get("method") not in {"POST", "PUT", "PATCH"}:
            await self.app(scope, receive, send)
            return

        limit = self._max_body_bytes
        for header_name, header_val in scope.get("headers") or ():
            if header_name.lower() == b"content-length":
                try:
                    if int(header_val.decode("ascii")) > limit:
                        response = self._build_413_response(limit)
                        await response(scope, receive, send)
                        return
                except (ValueError, UnicodeDecodeError):
                    pass
                break

        bytes_received = 0
        response_started = False

        async def bounded_receive() -> dict[str, Any]:
            nonlocal bytes_received
            message = await receive()
            if message.get("type") == "http.request":
                chunk = message.get("body", b"")
                bytes_received += len(chunk)
                if bytes_received > limit:
                    raise _BodyTooLargeError
            return message

        async def tracked_send(message: dict[str, Any]) -> None:
            nonlocal response_started
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, bounded_receive, tracked_send)
        except _BodyTooLargeError:
            if not response_started:
                response = self._build_413_response(limit)
                await response(scope, receive, send)


def _format_pydantic_field_errors(errors: list[dict]) -> list[dict]:
    """Convert FastAPI/Pydantic RequestValidationError items into structured field errors."""
    formatted: list[dict] = []
    for item in errors:
        loc = item.get("loc") or ()
        field_parts = [str(part) for part in loc if str(part) != "body"]
        field_name = ".".join(field_parts) if field_parts else "request"
        err_type = str(item.get("type") or "validation_error")
        msg = str(item.get("msg") or "Invalid field value.")
        formatted.append(
            {
                "valid": False,
                "field": field_name,
                "error_code": err_type,
                "message": msg,
                "suggestion": None,
                "severity": "BLOCKING",
            }
        )
    return formatted


async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    del request
    errors = exc.errors()
    field_errors = _format_pydantic_field_errors(errors)
    message = errors[0].get("msg", "Request validation failed") if errors else "Invalid request"
    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "code": "invalid_request",
                "message": message,
                "stage": "request",
            },
            "valid": False,
            "field_errors": field_errors,
        },
    )


async def http_error_handler(request: Request, exc: HTTPException) -> JSONResponse:
    del request
    detail = exc.detail if isinstance(exc.detail, dict) else {}
    body: dict = {
        "error": {
            "code": str(detail.get("code", "http_error")),
            "message": str(detail.get("message", "The request could not be completed.")),
            "stage": str(detail.get("stage", "api")),
        }
    }
    if "valid" in detail:
        body["valid"] = bool(detail["valid"])
    if isinstance(detail.get("field_errors"), list):
        body["field_errors"] = detail["field_errors"]
    return JSONResponse(status_code=exc.status_code, content=body)
