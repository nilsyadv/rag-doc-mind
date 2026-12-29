from typing import Any

import pytest
from fakes import FakeSparse, supported_answer
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.exceptions import ModelAPIError
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from qdrant_client import QdrantClient

from docmind.cache import AnswerCache, cache_key
from docmind.config import Settings
from docmind.domain import NOT_FOUND, Access, Answer, CheckedStatement, DocumentInfo
from docmind.errors import GenerationError
from docmind.generation.generator import Generator, load_generator
from docmind.index import ChunkStore
from docmind.query.rewrite import Rewriter
from docmind.rag import RagService
from docmind.retrieval.rerank import Reranker
from docmind.retrieval.retriever import Retriever

pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")

ASHA = Access(client="acme", user="asha")
RAVI = Access(client="acme", user="ravi")


class CountingModel:
    """Gives a different answer each time, so a repeated one must come from the cache."""

    def __init__(self) -> None:
        self.calls = 0
        self.found = True
        self.ending = "end_turn"
        self.busy = False

    def __call__(self, messages: list[Any]) -> dict[str, Any]:
        self.calls += 1
        if self.busy:
            raise ModelAPIError
        text = f"Answer {'ABCD'[self.calls - 1]}."
        parsed = supported_answer(messages, text, self.found)
        return {
            "raw": AIMessage("", response_metadata={"stop_reason": self.ending}),
            "parsed": parsed,
        }


@pytest.fixture
def model() -> CountingModel:
    return CountingModel()


def make_generator(model: CountingModel, backup: CountingModel | None = None) -> Generator:
    return Generator(
        RunnableLambda(model),
        RunnableLambda(backup) if backup else None,
        AnswerCache(10, 60),
        pause=lambda _: None,
    )


def chunk(text: str = "Some text.", **metadata: Any) -> Document:
    return Document(text, metadata={"source": "a.pdf", **metadata})


def test_repeated_question_does_not_call_the_model(model: CountingModel) -> None:
    generator = make_generator(model)
    first = generator.answer("How long is it?", [chunk()])
    assert generator.answer("  how LONG is\n it? ", [chunk()]) == first
    assert model.calls == 1


@pytest.mark.parametrize(
    ("question", "chunks"),
    [
        ("How long was it?", [chunk()]),
        ("How long is it?", [chunk("New text.")]),
        ("How long is it?", [chunk(page_start=2, page_end=2)]),
        ("How long is it?", [chunk(), chunk("More.")]),
        ("How long is it?", [Document("Some text.", metadata={"source": "b.pdf"})]),
    ],
    ids=["other words", "changed text", "other page", "more chunks", "other file"],
)
def test_any_difference_asks_the_model_again(
    model: CountingModel, question: str, chunks: list[Document]
) -> None:
    generator = make_generator(model)
    generator.answer("How long is it?", [chunk()])
    generator.answer(question, chunks)
    assert model.calls == 2


def test_same_place_from_different_files_is_not_mixed_up() -> None:
    one = Document("x", metadata={"source": "a", "heading": "b"})
    other = Document("x", metadata={"source": "a, b"})
    assert cache_key("why?", [one]) != cache_key("why?", [other])


def test_not_found_is_remembered(model: CountingModel) -> None:
    model.found = False
    generator = make_generator(model)
    for _ in range(2):
        assert generator.answer("why?", [chunk()]) == NOT_FOUND
    assert model.calls == 1


def test_unusable_reply_is_not_remembered(model: CountingModel) -> None:
    generator = make_generator(model)
    model.ending = "max_tokens"
    with pytest.raises(GenerationError):
        generator.answer("why?", [chunk()])
    model.ending = "end_turn"
    assert generator.answer("why?", [chunk()]).text == "Answer B."


def test_backup_answer_is_not_remembered(model: CountingModel) -> None:
    backup = CountingModel()
    generator = make_generator(model, backup)
    model.busy = True
    generator.answer("why?", [chunk()])
    model.busy = False
    generator.answer("why?", [chunk()])
    assert (model.calls, backup.calls) == (2, 1)


def test_remembered_answer_is_given_while_the_model_is_busy(model: CountingModel) -> None:
    generator = make_generator(model)
    first = generator.answer("why?", [chunk()])
    model.busy = True
    assert generator.answer("why?", [chunk()]) == first


def answer(text: str) -> Answer:
    return Answer(found=True, statements=(CheckedStatement(text=text, citations=(1,)),))


def test_answers_expire() -> None:
    time = [100.0]
    cache = AnswerCache(10, 60, now=lambda: time[0])
    cache.put("a", answer("1"))
    time[0] = 159
    assert cache.get("a") == answer("1")
    time[0] = 160
    assert cache.get("a") is None


def test_least_recently_used_answer_is_dropped_when_full() -> None:
    cache = AnswerCache(2, 60)
    cache.put("a", answer("1"))
    cache.put("b", answer("2"))
    cache.get("a")
    cache.put("c", answer("3"))
    assert [cache.get(key) is not None for key in "abc"] == [True, False, True]


def test_access_and_document_changes_apply_at_once(model: CountingModel) -> None:
    dense = DeterministicFakeEmbedding(size=8)
    store = ChunkStore(QdrantClient(":memory:"), "test", dense, FakeSparse())
    reranker = Reranker(score=lambda _, texts: [1.0] * len(texts), min_relevance=0, limit=5)
    service = RagService(
        Retriever(store, reranker, 20), Rewriter(RunnableLambda(model)), make_generator(model)
    )

    def save(text: str, *users: str) -> None:
        info = DocumentInfo(client="acme", allowed_users=users or None)
        store.save([chunk(text).model_copy(update={"id": text})], info, "v")

    save("First.")
    first = service.ask("why?", ASHA)
    assert service.ask("why?", RAVI) == first  # both may read the same text
    assert model.calls == 1

    save("First.", "asha")
    assert service.ask("why?", RAVI) == NOT_FOUND
    assert service.ask("why?", ASHA) == first
    assert model.calls == 1

    save("Second.", "asha")
    assert service.ask("why?", ASHA) != first
    store.delete("acme", "a.pdf")
    assert service.ask("why?", ASHA) == NOT_FOUND
    assert model.calls == 2


@pytest.mark.parametrize(("size", "expected"), [(0, False), (5, True)])
def test_size_zero_turns_it_off(monkeypatch: pytest.MonkeyPatch, size: int, expected: bool) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key")
    generator = load_generator(Settings(_env_file=None, answer_cache_size=size))
    assert (generator._cache is not None) is expected
