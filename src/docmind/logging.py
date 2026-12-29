"""Structured JSON logs on stderr, so CLI answers on stdout stay clean.

Every line written inside `track` has the same `track_id`, also from other threads.
"""

import logging
import sys
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import structlog
from structlog.typing import EventDict, FilteringBoundLogger, WrappedLogger

from docmind.config import LogLevel

REDACTED = "[redacted]"

# Safety net for the project rule: never log document text, questions or secrets.
# It matches top-level field names only, so do not rely on it for nested values.
_SENSITIVE_FIELDS = frozenset(
    {"answer", "api_key", "authorization", "password", "question", "snippet", "text", "token"}
)


def _redact(_logger: WrappedLogger, _method: str, event: EventDict) -> EventDict:
    for name in event:
        if name.lower() in _SENSITIVE_FIELDS or name.lower().endswith("_api_key"):
            event[name] = REDACTED
    return event


def configure_logging(level: LogLevel = "INFO") -> None:
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.format_exc_info,
            _redact,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelNamesMapping()[level]),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
    )


def get_logger(name: str) -> FilteringBoundLogger:
    logger: FilteringBoundLogger = structlog.get_logger(module=name)
    return logger


log = get_logger(__name__)

# Milliseconds of each step of the current request. Threads get a copy of the context, but the
# copy holds this same dict, so their steps are counted too.
_times: ContextVar[dict[str, int] | None] = ContextVar("times", default=None)


@contextmanager
def track(track_id: str | None = None) -> Iterator[dict[str, int]]:
    """Give one request or command an id, and collect the time of its steps."""
    times: dict[str, int] = {}
    token = _times.set(times)
    try:
        with structlog.contextvars.bound_contextvars(track_id=track_id or uuid.uuid4().hex):
            yield times
    finally:
        _times.reset(token)


def add_time(name: str, ms: int) -> None:
    """A step that runs twice, such as a second try, gets the sum."""
    times = _times.get()
    if times is not None:
        times[name] = times.get(name, 0) + ms


@contextmanager
def step(name: str) -> Iterator[dict[str, object]]:
    """Time one step. Put counts for its log line in the dict, never text of a document."""
    result: dict[str, object] = {}
    started = time.perf_counter()
    ending = "failed"
    log.debug(f"{name}_started")
    try:
        yield result
        ending = "done"
    finally:
        ms = round((time.perf_counter() - started) * 1000)
        add_time(name, ms)
        log.debug(f"{name}_{ending}", ms=ms, **result)
