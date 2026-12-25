import pytest
from fakes import FakeSparse
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from qdrant_client import QdrantClient

from docmind.config import Settings
from docmind.domain import Access, DocumentInfo, SearchFilter
from docmind.errors import RetrievalError
from docmind.index import ChunkStore
from docmind.retrieval.rerank import Reranker, load_reranker
from docmind.retrieval.retriever import Retriever

pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")

ASHA = Access(client="acme", user="asha")
RAVI = Access(client="acme", user="ravi")


class FakeScorer:
    """Scores a text as the number it contains, and remembers what it was shown."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def __call__(self, question: str, texts: list[str]) -> list[float]:
        self.seen += texts
        return [float(text) for text in texts]


@pytest.fixture
def scorer() -> FakeScorer:
    return FakeScorer()


def numbers(*texts: str) -> list[Document]:
    return [Document(text, id=text, metadata={"source": "a.pdf"}) for text in texts]


def test_best_chunks_come_first_up_to_the_limit(scorer: FakeScorer) -> None:
    reranker = Reranker(score=scorer, min_relevance=0, limit=2)
    kept = reranker.compress_documents(numbers("1", "3", "-2", "2"), "why?")
    assert [d.page_content for d in kept] == ["3", "2"]


def test_weak_chunks_are_dropped(scorer: FakeScorer) -> None:
    reranker = Reranker(score=scorer, min_relevance=0.5, limit=5)
    kept = reranker.compress_documents(numbers("-1", "0", "4"), "why?")
    assert [d.page_content for d in kept] == ["4", "0"]
    assert reranker.compress_documents(numbers("-1", "-9"), "why?") == []


def test_relevance_is_added_without_changing_the_original(scorer: FakeScorer) -> None:
    [original] = numbers("0")
    [kept] = Reranker(score=scorer, min_relevance=0, limit=5).compress_documents([original], "why?")
    assert kept.metadata == {"source": "a.pdf", "relevance": 0.5}
    assert kept.id == original.id
    assert original.metadata == {"source": "a.pdf"}


def test_nothing_to_rerank_skips_the_model() -> None:
    def fail(question: str, texts: list[str]) -> list[float]:
        raise AssertionError("the model must not run")

    assert Reranker(score=fail, min_relevance=0, limit=5).compress_documents([], "why?") == []


def test_unknown_rerank_model_is_reported() -> None:
    with pytest.raises(RetrievalError, match="no/such-model"):
        load_reranker(Settings(rerank_model="no/such-model"))


@pytest.fixture
def store() -> ChunkStore:
    dense = DeterministicFakeEmbedding(size=8)
    return ChunkStore(QdrantClient(":memory:"), "test", dense, FakeSparse())


def make_retriever(store: ChunkStore, scorer: FakeScorer, candidates: int = 20) -> Retriever:
    return Retriever(store, Reranker(score=scorer, min_relevance=0.5, limit=5), candidates)


def test_reranker_never_sees_hidden_chunks(store: ChunkStore, scorer: FakeScorer) -> None:
    private = DocumentInfo(client="acme", allowed_users=("asha",))
    store.save(numbers("1", "2"), private, "v1")
    retriever = make_retriever(store, scorer)
    assert retriever.search("why?", RAVI) == []
    assert scorer.seen == []
    assert [d.page_content for d in retriever.search("why?", ASHA)] == ["2", "1"]


def test_filters_and_candidate_limit_reach_the_search(
    store: ChunkStore, scorer: FakeScorer
) -> None:
    store.save(numbers(*"123456789"), DocumentInfo(client="acme"), "v1")
    retriever = make_retriever(store, scorer, candidates=3)
    assert retriever.search("why?", ASHA, SearchFilter(source="other.pdf")) == []
    assert len(retriever.search("why?", ASHA)) == 3
    assert len(scorer.seen) == 3


def test_empty_question_is_rejected(store: ChunkStore, scorer: FakeScorer) -> None:
    with pytest.raises(RetrievalError, match="empty"):
        make_retriever(store, scorer).search("  ", ASHA)
