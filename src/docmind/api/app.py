"""The HTTP API. Start it with `make run`."""

import re
import time
from collections.abc import Mapping

import structlog
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from docmind.accounts import RecordLine
from docmind.api.deps import Services, load_services
from docmind.api.routes import accounts, admin, ask, documents, health, record
from docmind.config import get_settings
from docmind.errors import (
    AccountExistsError,
    AnswerTooLongError,
    DocMindError,
    GenerationError,
    IngestionError,
    ModelBusyError,
    StorageError,
    TooManyDocumentsError,
    TooManyQuestionsError,
    UnknownAccountError,
)
from docmind.logging import configure_logging, get_logger, track

log = get_logger(__name__)

# What a caller may send as X-Track-Id. Anything else could forge or flood the log.
_TRACK_ID = re.compile(rb"[A-Za-z0-9._-]{1,64}")


def create_app(services: Services | None = None) -> FastAPI:
    if services is None:
        settings = get_settings()
        configure_logging(settings.log_level)
        services = load_services(settings)

    app = FastAPI(title="DocMind")
    app.state.services = services
    for route in (accounts, admin, ask, documents, health, record):
        app.include_router(route.router)
    for kind in (DocMindError, StarletteHTTPException, RequestValidationError):
        app.add_exception_handler(kind, _on_error)
    # The last one added runs first.
    app.add_middleware(BodyLimit, max_bytes=services.max_upload_bytes)
    app.add_middleware(RequestLog)
    return app


async def _on_error(_request: Request, err: Exception) -> JSONResponse:
    code, detail = status.HTTP_500_INTERNAL_SERVER_ERROR, "something went wrong"
    headers: dict[str, str] = {}
    match err:
        case StarletteHTTPException():
            return _error(err.detail, err.status_code, err.headers)
        case RequestValidationError():
            return _error(jsonable_encoder(err.errors()), status.HTTP_422_UNPROCESSABLE_CONTENT)
        # Written for the person who sent the document or the question.
        case IngestionError() | AnswerTooLongError():
            code, detail = status.HTTP_422_UNPROCESSABLE_CONTENT, str(err)
        case AccountExistsError() | TooManyDocumentsError():
            code, detail = status.HTTP_409_CONFLICT, str(err)
        case UnknownAccountError():
            code, detail = status.HTTP_404_NOT_FOUND, str(err)
        case TooManyQuestionsError():
            code, detail = status.HTTP_429_TOO_MANY_REQUESTS, str(err)
            headers["Retry-After"] = str(err.retry_after_s)
        case ModelBusyError():
            code, detail = status.HTTP_503_SERVICE_UNAVAILABLE, str(err)
            headers["Retry-After"] = "60"
        case GenerationError():
            code, detail = status.HTTP_502_BAD_GATEWAY, "the answer model is unavailable"
        case StorageError():
            code, detail = status.HTTP_503_SERVICE_UNAVAILABLE, "the storage is unavailable"
    log.warning("request_failed", error=type(err).__name__, reason=str(err))
    return _error(detail, code, headers)


def _error(detail: object, code: int, headers: Mapping[str, str] | None = None) -> JSONResponse:
    track_id = structlog.contextvars.get_contextvars().get("track_id")
    return JSONResponse({"detail": detail, "track_id": track_id}, code, headers)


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


async def _finish_record(scope: Scope, code: int) -> None:
    """Before the reply, so that whoever gets it can already see the result in the record."""
    line: RecordLine | None = scope.get("state", {}).get("record_line")
    if line is None:
        return
    try:
        await run_in_threadpool(line.finish, code)
    except StorageError as err:
        # The action has happened, and its line is there without a result.
        log.error("record_not_finished", reason=str(err))


class RequestLog:
    """Gives each request a track id, and logs its result and times without any of its content."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        sent = dict(scope["headers"]).get(b"x-track-id", b"")
        started = time.perf_counter()
        code = status.HTTP_500_INTERNAL_SERVER_ERROR
        replied = False

        async def tagged(message: Message) -> None:
            nonlocal code, replied
            if message["type"] == "http.response.start":
                code, replied = message["status"], True
                await _finish_record(scope, code)
                message["headers"] = [
                    *message.get("headers", []),
                    (b"x-track-id", track_id.encode()),
                ]
            await send(message)

        with track(sent.decode() if _TRACK_ID.fullmatch(sent) else None) as times:
            track_id: str = structlog.contextvars.get_contextvars()["track_id"]
            log.debug("request_started", method=scope["method"])
            try:
                await self._app(scope, receive, tagged)
            except Exception as err:
                # Only the type, because the message can hold text of a document.
                log.error("request_crashed", error=type(err).__name__)
                if not replied:
                    await _error("something went wrong", code)(scope, receive, tagged)
                raise
            finally:
                log.info(
                    "request",
                    method=scope["method"],
                    # The pattern, not the address, which can hold a document's name.
                    route=getattr(scope.get("route"), "path", None),
                    status=code,
                    ms=round((time.perf_counter() - started) * 1000),
                    steps_ms=times,
                )
