"""Calls the configured LLM, and accepts only a complete, well-formed reply."""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.exceptions import ModelError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel

from docmind.config import Settings
from docmind.errors import AnswerTooLongError, ConfigError, GenerationError, ModelBusyError
from docmind.logging import get_logger

log = get_logger(__name__)

# Models may think before they answer, and that counts towards this limit.
_MAX_TOKENS = 16_000
_PAUSE_S = 2
_GROQ_URL = "https://api.groq.com/openai/v1"

# How providers say that a reply was cut off.
_CUT_OFF = {"max_tokens", "length"}
# How they say that it was refused or does not match the format.
_BAD_ENDINGS = {
    "refusal",
    "schema_enforcement_failed",
    "content_filter",
    "safety",
}

type StructuredModel = Runnable[list[BaseMessage], dict[str, Any]]


class ToolChoice(BaseModel):
    """The one tool a model wants to use. The caller must check the name and the values."""

    # None if it chose none, or several.
    name: str | None
    values: dict[str, Any] = {}


@dataclass(frozen=True)
class Reply[T: BaseModel]:
    parsed: T
    # "main" or "backup".
    answered_by: str
    input_tokens: int | None
    output_tokens: int | None


class ModelCaller[T: BaseModel]:
    def __init__(
        self,
        schema: type[T],
        model: StructuredModel,
        backup: StructuredModel | None = None,
        pause: Callable[[float], None] = time.sleep,
    ) -> None:
        """Models return the raw message as `raw`, and a `schema` or None as `parsed`."""
        self._schema = schema
        self._model = model
        self._backup = backup
        self._pause = pause

    def ask(self, messages: list[BaseMessage]) -> Reply[T]:
        answered_by, reply = self._try_twice(messages)
        raw, parsed = reply["raw"], reply["parsed"]
        details = raw.response_metadata
        # Claude, then Ollama, then the others.
        names = ("stop_reason", "done_reason", "finish_reason")
        ending = next((str(details[name]).lower() for name in names if details.get(name)), "")
        if ending in _CUT_OFF:
            raise AnswerTooLongError("the answer was too long, ask a narrower question")
        if ending in _BAD_ENDINGS or not isinstance(parsed, self._schema):
            raise GenerationError(f"the answer model gave no usable answer ({ending or 'unknown'})")
        usage = raw.usage_metadata or {}
        return Reply(parsed, answered_by, usage.get("input_tokens"), usage.get("output_tokens"))

    def _try_twice(self, messages: list[BaseMessage]) -> tuple[str, dict[str, Any]]:
        """The backup second, or the same model again without one."""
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
    except GenerationError:  # from ollama.py, already clear
        raise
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


def load_models(
    settings: Settings, schema: type[BaseModel], timeout_s: int
) -> tuple[StructuredModel, StructuredModel | None]:
    """The main model and the backup, if one is set. `timeout_s` is for each try."""
    if settings.llm_model_name is None:
        raise ConfigError(f"set DOCMIND_LLM_MODEL in .env to use {settings.llm_provider}")
    backup = settings.llm_backup_model
    return (
        _load_structured(settings, settings.llm_model_name, timeout_s, schema),
        _load_structured(settings, backup, timeout_s, schema) if backup else None,
    )


def load_tool_models(
    settings: Settings, tools: Sequence[dict[str, Any]], timeout_s: int
) -> tuple[StructuredModel, StructuredModel | None]:
    """Like `load_models`, but a model replies with a `ToolChoice`. It runs no tool itself."""
    if settings.llm_model_name is None:
        raise ConfigError(f"set DOCMIND_LLM_MODEL in .env to use {settings.llm_provider}")
    backup = settings.llm_backup_model
    return (
        _load_with_tools(settings, settings.llm_model_name, timeout_s, tools),
        _load_with_tools(settings, backup, timeout_s, tools) if backup else None,
    )


def _load_with_tools(
    settings: Settings, name: str, timeout_s: int, tools: Sequence[dict[str, Any]]
) -> StructuredModel:
    model = _load_model(settings, name, timeout_s).bind_tools(tools) | RunnableLambda(read_choice)
    if settings.llm_provider == "ollama":
        from docmind.generation.ollama import with_clear_errors

        return with_clear_errors(model, name)
    return model


def read_choice(message: AIMessage) -> dict[str, Any]:
    calls = message.tool_calls
    choice: ToolChoice | None = ToolChoice(name=None)
    if message.invalid_tool_calls:
        choice = None
    elif len(calls) == 1:
        choice = ToolChoice(name=calls[0]["name"], values=calls[0]["args"])
    return {"raw": message, "parsed": choice}


def _load_structured(
    settings: Settings, name: str, timeout_s: int, schema: type[BaseModel]
) -> StructuredModel:
    model = _load_model(settings, name, timeout_s)
    if settings.llm_provider == "ollama":
        from docmind.generation.ollama import short, with_clear_errors

        return with_clear_errors(_structured(model, short(schema)), name)
    return _structured(model, schema)


def _structured(model: BaseChatModel, schema: type[BaseModel]) -> StructuredModel:
    # Newer Claude models reject the forced tool call that LangChain uses by default.
    structured = model.with_structured_output(schema, method="json_schema", include_raw=True)
    return structured  # type: ignore[return-value]  # typed for the case without include_raw


def _load_model(settings: Settings, name: str, timeout_s: int) -> BaseChatModel:
    provider = settings.llm_provider
    if missing := settings.missing_llm_key:
        raise ConfigError(f"set {missing} in .env to use {provider}")
    options: dict[str, Any] = {
        "model": name,
        "api_key": settings.llm_api_key,
        "max_tokens": _MAX_TOKENS,
        "timeout": timeout_s,
        # ModelCaller does the second try. The library's own would add to the wait.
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
            case "groq":
                from langchain_openai import ChatOpenAI

                # Thinking would use up Groq's limit of output tokens per minute. Its other
                # models do not know "none".
                effort = "none" if name.startswith("qwen/") else None
                return ChatOpenAI(**options, base_url=_GROQ_URL, reasoning_effort=effort)
            case "ollama":
                from docmind.generation.ollama import load_ollama

                return load_ollama(name, settings.ollama_url, timeout_s)
    except ImportError as err:
        raise ConfigError(f"run `uv sync --extra {provider}` to use {provider}") from err
