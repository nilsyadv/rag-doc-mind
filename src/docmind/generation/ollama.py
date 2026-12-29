"""Runs the answer model on our own machine with Ollama. No key, and no text leaves it."""

from typing import Any

import httpx
from langchain_core.exceptions import ModelAPIError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_ollama import ChatOllama
from ollama import ResponseError

from docmind.errors import GenerationError

# Ollama cuts a longer prompt without an error, so sources would go missing. The usual
# prompt is about 3,000 tokens. A larger context needs more memory.
_CONTEXT_TOKENS = 16_384
# Part of the context. Stops a small model that repeats itself without end.
_MAX_TOKENS = 4_096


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
    """Ollama's library does not use LangChain's error types, so say here what went wrong."""

    def ask(messages: list[BaseMessage]) -> dict[str, Any]:
        try:
            return model.invoke(messages)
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

    return RunnableLambda(ask)
