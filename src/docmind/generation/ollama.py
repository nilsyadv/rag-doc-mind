"""Runs the answer model on our own machine with Ollama. No key, and no text leaves it."""

from typing import Any

import httpx
from langchain_core.exceptions import ModelAPIError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_ollama import ChatOllama
from ollama import ResponseError
from pydantic import BaseModel, Field

from docmind.domain import ModelAnswer, Quote, Statement
from docmind.errors import GenerationError
from docmind.logging import add_time

# Ollama cuts a longer prompt without an error, so sources would go missing. The usual
# prompt is about 3,000 tokens. A larger context needs more memory.
_CONTEXT_TOKENS = 16_384
# Part of the context. A usual answer has about 250, and a slow machine writes 10 a second.
_MAX_TOKENS = 1_500
# A small model answers a broad question with everything it finds, until it is cut off. Ollama
# enforces these while the model writes, so it finishes its answer instead.
MAX_STATEMENTS = 6
_MAX_QUOTES = 2


# Not docstrings, for the same reason as in domain.py.
class _ShortStatement(Statement):
    quotes: list[Quote] = Field(max_length=_MAX_QUOTES)


class ShortAnswer(ModelAnswer):
    statements: list[_ShortStatement] = Field(max_length=MAX_STATEMENTS)  # type: ignore[assignment]  # narrower, and only read


def short(schema: type[BaseModel]) -> type[BaseModel]:
    return ShortAnswer if schema is ModelAnswer else schema


def load_ollama(name: str, url: str, timeout_s: int) -> BaseChatModel:
    return ChatOllama(
        model=name,
        base_url=url,
        num_ctx=_CONTEXT_TOKENS,
        num_predict=_MAX_TOKENS,
        # Quotes must be copied word for word, so take the most likely word every time.
        temperature=0,
        # Thinking takes minutes on a small machine.
        reasoning=False,
        client_kwargs={"timeout": timeout_s},
    )


def with_clear_errors(
    model: Runnable[list[BaseMessage], dict[str, Any]], name: str
) -> Runnable[list[BaseMessage], dict[str, Any]]:
    """Ollama's library does not use LangChain's error types, so say here what went wrong.

    An answer that reached the limit of statements is marked as partial.
    """

    def ask(messages: list[BaseMessage]) -> dict[str, Any]:
        try:
            reply = model.invoke(messages)
        except httpx.ConnectError as err:
            raise GenerationError(
                "Ollama is not running, start it or check DOCMIND_OLLAMA_URL"
            ) from err
        except ResponseError as err:
            if err.status_code == httpx.codes.NOT_FOUND:
                raise GenerationError(f"run `ollama pull {name}` to download the model") from err
            if err.status_code == httpx.codes.SERVICE_UNAVAILABLE:
                raise ModelAPIError("Ollama is busy") from err
            raise
        _add_times(reply["raw"].response_metadata)
        return _mark_if_full(reply)

    return RunnableLambda(ask)


def _add_times(details: dict[str, Any]) -> None:
    """Ollama says where its time went, in nanoseconds."""
    parts = {
        "model_load": "load_duration",
        "model_read": "prompt_eval_duration",
        "model_write": "eval_duration",
    }
    for name, field in parts.items():
        add_time(name, round((details.get(field) or 0) / 1_000_000))


def _mark_if_full(reply: dict[str, Any]) -> dict[str, Any]:
    answer = reply["parsed"]
    if isinstance(answer, ModelAnswer) and len(answer.statements) >= MAX_STATEMENTS:
        # The model may have had more to say.
        return {**reply, "parsed": answer.model_copy(update={"partial": True})}
    return reply
