"""Asks the configured answer model, and accepts only a complete, well-formed reply."""

import time
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.documents import Document
from langchain_core.exceptions import ModelError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable

from docmind.cache import AnswerCache, cache_key
from docmind.config import Settings
from docmind.domain import NOT_FOUND, Answer, ModelAnswer
from docmind.errors import ConfigError, GenerationError, ModelBusyError
from docmind.generation.citations import check_citations
from docmind.generation.context import build_messages
from docmind.logging import get_logger

log = get_logger(__name__)

# Models may think before they answer, and that counts towards this limit.
_MAX_TOKENS = 16_000
_PAUSE_S = 2

# How providers say that a reply was refused, cut off or does not match the format.
_BAD_ENDINGS = {
    "refusal",
    "schema_enforcement_failed",
    "max_tokens",
    "length",
    "content_filter",
    "safety",
}

type StructuredModel = Runnable[list[BaseMessage], dict[str, Any]]


class Generator:
    def __init__(
        self,
        model: StructuredModel,
        backup: StructuredModel | None = None,
        cache: AnswerCache | None = None,
        pause: Callable[[float], None] = time.sleep,
    ) -> None:
        """Models return the raw message as `raw` and the ModelAnswer, or None, as `parsed`."""
        self._model = model
        self._backup = backup
        self._cache = cache
        self._pause = pause

    def answer(self, question: str, chunks: Sequence[Document]) -> Answer:
        if not chunks:
            return NOT_FOUND
        key = cache_key(question, chunks)
        if self._cache and (saved := self._cache.get(key)):
            log.info("question_answered", answered_by="cache", found=saved.found)
            return saved

        answered_by, reply = self._ask(build_messages(question, chunks))
        raw, parsed = reply["raw"], reply["parsed"]
        details = raw.response_metadata
        ending = str(details.get("stop_reason") or details.get("finish_reason") or "").lower()
        if ending in _BAD_ENDINGS or not isinstance(parsed, ModelAnswer):
            raise GenerationError(f"the answer model gave no usable answer ({ending or 'unknown'})")

        answer = check_citations(parsed, chunks)
        usage = raw.usage_metadata or {}
        log.info(
            "question_answered",
            answered_by=answered_by,
            found=answer.found,
            model_found=parsed.found,
            citations=len(answer.citations),
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
        )
        # A backup's answer is not kept, so the main model answers once it is free again.
        if self._cache and answered_by == "main":
            self._cache.put(key, answer)
        return answer

    def _ask(self, messages: list[BaseMessage]) -> tuple[str, dict[str, Any]]:
        """Try twice at most: the backup second, or the same model again without one."""
        try:
            return "main", _call("answer model", self._model, messages)
        except ModelBusyError:
            if self._backup:
                return "backup", _call("backup answer model", self._backup, messages)
            self._pause(_PAUSE_S)
            return "main", _call("answer model", self._model, messages)


def _call(name: str, model: StructuredModel, messages: list[BaseMessage]) -> dict[str, Any]:
    try:
        return model.invoke(messages)
    except Exception as err:  # not every library error is a ModelError
        kind = type(err).__name__
        if _is_temporary(err):
            log.warning("answer_model_busy", model=name, error=kind)
            raise ModelBusyError("the answer model is busy, try again in a minute") from err
        if isinstance(err, ModelError):
            raise GenerationError(
                f"the {name} rejected the request, check the key and model name ({kind})"
            ) from err
        raise GenerationError(f"the {name} failed ({kind})") from err


def _is_temporary(err: Exception) -> bool:
    if isinstance(err, ModelError):
        return err.is_retryable
    # Gemini's library lets timeouts through as errors of its HTTP library, httpx or httpx2.
    return any(base.__name__ == "TransportError" for base in type(err).__mro__)


def load_generator(settings: Settings) -> Generator:
    if settings.llm_model_name is None:
        raise ConfigError(f"set DOCMIND_LLM_MODEL in .env to use {settings.llm_provider}")
    backup = settings.llm_backup_model
    size, lifetime_s = settings.answer_cache_size, settings.answer_cache_hours * 3600
    return Generator(
        _structured(_load_model(settings, settings.llm_model_name)),
        _structured(_load_model(settings, backup)) if backup else None,
        AnswerCache(size, lifetime_s) if size else None,
    )


def _structured(model: BaseChatModel) -> StructuredModel:
    # Newer Claude models reject the forced tool call that LangChain uses by default.
    structured = model.with_structured_output(ModelAnswer, method="json_schema", include_raw=True)
    return structured  # type: ignore[return-value]  # typed for the case without include_raw


def _load_model(settings: Settings, name: str) -> BaseChatModel:
    provider, key = settings.llm_provider, settings.llm_api_key
    if key is None:
        raise ConfigError(f"set {settings.llm_api_key_name} in .env to use {provider}")
    options: dict[str, Any] = {
        "model": name,
        "api_key": key,
        "max_tokens": _MAX_TOKENS,
        "timeout": settings.llm_timeout_s,
        # Generator does the second try. The library's own would add to the wait.
        "max_retries": 0,
    }
    # Imported here because each client installs only the library it uses.
    try:
        match provider:
            case "claude":
                from langchain_anthropic import ChatAnthropic

                return ChatAnthropic(**options)
            case "gemini":
                from langchain_google_genai import ChatGoogleGenerativeAI

                return ChatGoogleGenerativeAI(**options)
            case "grok":
                from langchain_xai import ChatXAI

                return ChatXAI(**options)
            case "deepseek":
                from langchain_deepseek import ChatDeepSeek

                return ChatDeepSeek(**options)
    except ImportError as err:
        raise ConfigError(f"run `uv sync --extra {provider}` to use {provider}") from err
