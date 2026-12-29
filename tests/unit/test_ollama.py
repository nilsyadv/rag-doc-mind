from typing import Any

import httpx
import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableLambda
from langchain_ollama import ChatOllama
from ollama import ResponseError

from docmind.config import Settings
from docmind.domain import ModelAnswer, Quote, Statement
from docmind.errors import AnswerTooLongError, ConfigError, GenerationError, ModelBusyError
from docmind.generation.generator import Generator, load_generator
from docmind.generation.ollama import MAX_STATEMENTS, load_ollama, short, with_clear_errors
from docmind.logging import track
from docmind.query.rewrite import StandaloneQuestion

CHUNKS = [Document("Return within 30 days.", metadata={"source": "a.docx", "heading": "Refunds"})]
QUOTE = Quote(source=1, quote="Return within 30 days.")
REPLY = ModelAnswer(
    found=True,
    statements=[Statement(text="Within 30 days.", quotes=[QUOTE])],
    partial=False,
    confidence="high",
)


class Script:
    """Raises or returns one prepared result per call."""

    def __init__(self, *results: Exception | dict[str, Any]) -> None:
        self._results = list(results)

    def __call__(self, messages: list[BaseMessage]) -> dict[str, Any]:
        result = self._results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def reply(done_reason: str = "stop") -> dict[str, Any]:
    return {"raw": AIMessage("", response_metadata={"done_reason": done_reason}), "parsed": REPLY}


def generator(*results: Exception | dict[str, Any]) -> Generator:
    model = with_clear_errors(RunnableLambda(Script(*results)), "qwen3:8b")
    return Generator(model, pause=lambda _: None)


def test_loads_without_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCMIND_LLM_PROVIDER", "ollama")
    with pytest.raises(ConfigError, match="DOCMIND_LLM_MODEL"):
        load_generator(Settings(_env_file=None))
    monkeypatch.setenv("DOCMIND_LLM_MODEL", "qwen3:8b")
    settings = Settings(_env_file=None)
    assert settings.missing_llm_key is None
    load_generator(settings)


def test_settings_reach_the_model() -> None:
    model = load_ollama("qwen3:8b", "http://elsewhere:1234", 180)
    assert isinstance(model, ChatOllama)
    assert (model.model, model.base_url) == ("qwen3:8b", "http://elsewhere:1234")
    assert model.client_kwargs == {"timeout": 180}
    assert model.reasoning is False
    # Ollama's own default context cuts long prompts without an error.
    assert model.num_ctx is not None and model.num_predict is not None
    assert model.num_ctx - model.num_predict > 10_000


def test_answers_like_any_other_provider() -> None:
    assert generator(reply()).answer("How long?", CHUNKS).found


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (httpx.ConnectError("refused"), "Ollama is not running"),
        (ResponseError("model not found", 404), "ollama pull qwen3:8b"),
        (ResponseError("out of memory", 500), "answer model failed"),
    ],
)
def test_setup_problems_are_named_and_not_tried_again(error: Exception, message: str) -> None:
    with pytest.raises(GenerationError, match=message) as caught:
        generator(error, reply()).answer("How long?", CHUNKS)
    assert not isinstance(caught.value, ModelBusyError)


@pytest.mark.parametrize("error", [ResponseError("busy", 503), httpx.ReadTimeout("slow")])
def test_busy_or_slow_gets_a_second_try(error: Exception) -> None:
    assert generator(error, reply()).answer("How long?", CHUNKS).found
    with pytest.raises(ModelBusyError):
        generator(error, error).answer("How long?", CHUNKS)


def test_cut_off_answer_is_not_shown() -> None:
    with pytest.raises(AnswerTooLongError, match="narrower question"):
        generator(reply("length")).answer("How long?", CHUNKS)


def test_only_answers_are_kept_short() -> None:
    schema = short(ModelAnswer).model_json_schema()
    assert schema["properties"]["statements"]["maxItems"] == MAX_STATEMENTS
    assert "maxItems" not in str(ModelAnswer.model_json_schema())
    assert short(StandaloneQuestion) is StandaloneQuestion


@pytest.mark.parametrize(
    ("count", "partial"), [(MAX_STATEMENTS - 1, False), (MAX_STATEMENTS, True)]
)
def test_answer_that_reached_the_limit_is_partial(count: int, partial: bool) -> None:
    full = REPLY.model_copy(update={"statements": REPLY.statements * count})
    answer = generator({**reply(), "parsed": full}).answer("Tell me everything.", CHUNKS)
    assert (len(answer.statements), answer.partial) == (count, partial)


def test_says_where_the_time_of_the_model_went() -> None:
    timed = reply()
    timed["raw"].response_metadata |= {"prompt_eval_duration": 12_400_000_000, "eval_duration": 5}
    with track() as times:
        generator(timed).answer("How long?", CHUNKS)
    assert (times["model_load"], times["model_read"], times["model_write"]) == (0, 12_400, 0)
