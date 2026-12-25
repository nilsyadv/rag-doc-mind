"""Asks the configured answer model, and accepts only a complete, well-formed reply."""

from collections.abc import Sequence
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable

from docmind.config import Settings
from docmind.domain import NOT_FOUND, Answer, ModelAnswer
from docmind.errors import ConfigError, GenerationError
from docmind.generation.citations import check_citations
from docmind.generation.context import build_messages
from docmind.logging import get_logger

log = get_logger(__name__)

# Models may think before they answer, and that counts towards this limit.
_MAX_TOKENS = 16_000
_TIMEOUT_S = 120
_MAX_RETRIES = 2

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
    def __init__(self, model: StructuredModel) -> None:
        """`model` returns the raw message as `raw` and the ModelAnswer, or None, as `parsed`."""
        self._model = model

    def answer(self, question: str, chunks: Sequence[Document]) -> Answer:
        if not chunks:
            return NOT_FOUND
        try:
            reply = self._model.invoke(build_messages(question, chunks))
        except Exception as err:  # the providers' libraries share no base class
            raise GenerationError(f"the answer model failed ({type(err).__name__})") from err

        raw, parsed = reply["raw"], reply["parsed"]
        details = raw.response_metadata
        ending = str(details.get("stop_reason") or details.get("finish_reason") or "").lower()
        if ending in _BAD_ENDINGS or not isinstance(parsed, ModelAnswer):
            raise GenerationError(f"the answer model gave no usable answer ({ending or 'unknown'})")

        answer = check_citations(parsed, chunks)
        usage = raw.usage_metadata or {}
        log.info(
            "question_answered",
            found=answer.found,
            model_found=parsed.found,
            citations=len(answer.citations),
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
        )
        return answer


def load_generator(settings: Settings) -> Generator:
    # Newer Claude models reject the forced tool call that LangChain uses by default.
    model = _load_model(settings).with_structured_output(
        ModelAnswer, method="json_schema", include_raw=True
    )
    return Generator(model)  # type: ignore[arg-type]  # typed for the case without include_raw


def _load_model(settings: Settings) -> BaseChatModel:
    provider, key = settings.llm_provider, settings.llm_api_key
    if key is None:
        raise ConfigError(f"set {settings.llm_api_key_name} in .env to use {provider}")
    if settings.llm_model_name is None:
        raise ConfigError(f"set DOCMIND_LLM_MODEL in .env to use {provider}")
    options: dict[str, Any] = {
        "model": settings.llm_model_name,
        "api_key": key,
        "max_tokens": _MAX_TOKENS,
        "timeout": _TIMEOUT_S,
        "max_retries": _MAX_RETRIES,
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
