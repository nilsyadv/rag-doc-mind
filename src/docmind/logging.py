"""Structured JSON logs on stderr, so CLI answers on stdout stay clean."""

import logging
import sys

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
