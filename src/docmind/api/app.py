"""The HTTP API. Start it with `make run`."""

import time
import uuid

import structlog
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from docmind.api.deps import Services, load_services
from docmind.api.routes import admin, ask, documents, health
from docmind.config import get_settings
from docmind.errors import (
    AnswerTooLongError,
    DocMindError,
    GenerationError,
    IngestionError,
    ModelBusyError,
    StorageError,
)
from docmind.logging import configure_logging, get_logger

log = get_logger(__name__)


def create_app(services: Services | None = None) -> FastAPI:
    if services is None:
        settings = get_settings()
        configure_logging(settings.log_level)
        services = load_services(settings)

    app = FastAPI(title="DocMind")
    app.state.services = services
    for route in (admin, ask, documents, health):
        app.include_router(route.router)
    app.add_exception_handler(DocMindError, _on_error)
    # The last one added runs first.
    app.add_middleware(BodyLimit, max_bytes=services.max_upload_bytes)
    app.add_middleware(RequestLog)
    return app


async def _on_error(_request: Request, err: Exception) -> JSONResponse:
    code, detail = status.HTTP_500_INTERNAL_SERVER_ERROR, "something went wrong"
    headers: dict[str, str] = {}
    match err:
        # Written for the person who sent the document or the question.
        case IngestionError() | AnswerTooLongError():
            code, detail = status.HTTP_422_UNPROCESSABLE_CONTENT, str(err)
        case ModelBusyError():
            code, detail = status.HTTP_503_SERVICE_UNAVAILABLE, str(err)
            headers["Retry-After"] = "60"
        case GenerationError():
            code, detail = status.HTTP_502_BAD_GATEWAY, "the answer model is unavailable"
        case StorageError():
            code, detail = status.HTTP_503_SERVICE_UNAVAILABLE, "the document store is unavailable"
    log.warning("request_failed", error=type(err).__name__, reason=str(err))
    return JSONResponse({"detail": detail}, code, headers)


class BodyLimit:
    """Stops reading a request that is too large, whatever size it claims to be."""

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self._app = app
        self._max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        received = 0

        async def limited() -> Message:
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > self._max_bytes:
                raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "the request is too large")
            return message

        await self._app(scope, limited, send)


class RequestLog:
    """Gives each request an id, and logs its result without any of its content."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        request_id = uuid.uuid4().hex
        started = time.perf_counter()
        code = status.HTTP_500_INTERNAL_SERVER_ERROR

        async def tagged(message: Message) -> None:
            nonlocal code
            if message["type"] == "http.response.start":
                code = message["status"]
                message["headers"] = [
                    *message.get("headers", []),
                    (b"x-request-id", request_id.encode()),
                ]
            await send(message)

        with structlog.contextvars.bound_contextvars(request_id=request_id):
            try:
                await self._app(scope, receive, tagged)
            finally:
                log.info(
                    "request",
                    method=scope["method"],
                    # The pattern, not the address, which can hold a document's name.
                    route=getattr(scope.get("route"), "path", None),
                    status=code,
                    ms=round((time.perf_counter() - started) * 1000),
                )
