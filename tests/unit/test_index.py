from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import pytest
from fakes import FakeSparse
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from pydantic import ValidationError
from qdrant_client import QdrantClient

from docmind.config import Settings
from docmind.domain import Access, DocumentInfo, SearchFilter
from docmind.errors import StorageError
from docmind.index import ChunkStore, open_store

pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")

ASHA = Access(client="acme", user="asha")
RAVI = Access(client="acme", user="ravi")
START = datetime(2026, 1, 1, tzinfo=UTC)


class Clock:
    def __init__(self) -> None:
        self.time = START

    def __call__(self) -> datetime:
        return self.time


@pytest.fixture
def qdrant() -> QdrantClient:
    return QdrantClient(":memory:")


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def store(qdrant: QdrantClient, clock: Clock) -> ChunkStore:
    return ChunkStore(qdrant, "test", DeterministicFakeEmbedding(size=8), FakeSparse(), clock)


def chunks(*texts: str, source: str = "report.pdf") -> list[Document]:
    return [
        Document(text, id=f"{source}-{text}", metadata={"source": source, "chunk_index": i})
        for i, text in enumerate(texts)
    ]


def found(store: ChunkStore, access: Access = ASHA, where: SearchFilter | None = None) -> set[str]:
    return {d.page_content for d in store.search("anything", access, limit=50, where=where)}


def test_saved_chunk_keeps_its_details(store: ChunkStore) -> None:
    info = DocumentInfo(client="acme", doc_type="policy", tags=("hr", "leave"))
    store.save(chunks("text"), info, "v1")
    metadata = store.search("text", ASHA, limit=1)[0].metadata
    expected = {
        "source": "report.pdf",
        "chunk_index": 0,
        "client": "acme",
        "allowed_users": ["*"],
        "uploaded_at": "2026-01-01T00:00:00+00:00",
        "doc_type": "policy",
        "tags": ["hr", "leave"],
        "version": "v1",
        "chunk_count": 1,
    }
    assert expected.items() <= metadata.items()


def test_new_version_replaces_only_that_document(store: ChunkStore) -> None:
    info = DocumentInfo(client="acme")
    store.save(chunks("old one", "shared", "old two"), info, "v1")
    store.save(chunks("other", source="other.pdf"), info, "v1")
    store.save(chunks("new", "shared"), info, "v1")
    assert found(store) == {"new", "shared", "other"}


def test_saving_twice_makes_no_duplicates(store: ChunkStore, qdrant: QdrantClient) -> None:
    for _ in range(2):
        store.save(chunks("one", "two"), DocumentInfo(client="acme"), "v1")
    assert qdrant.count("test").count == 2


def test_failed_save_keeps_the_old_version(
    store: ChunkStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    store.save(chunks("old"), DocumentInfo(client="acme"), "v1")

    def fail(*_: object, **__: object) -> None:
        raise RuntimeError("embedding failed")

    with monkeypatch.context() as patch:
        patch.setattr(FakeSparse, "embed_documents", fail)
        with pytest.raises(RuntimeError):
            store.save(chunks("new"), DocumentInfo(client="acme"), "v1")
    assert found(store) == {"old"}


def test_clients_with_the_same_file_stay_separate(store: ChunkStore) -> None:
    globex = Access(client="globex", user="asha")
    for client in ("acme", "globex"):
        store.save(chunks("same text"), DocumentInfo(client=client), "v1")
    store.save(chunks("acme update"), DocumentInfo(client="acme"), "v1")
    assert found(store, ASHA) == {"acme update"}
    assert found(store, globex) == {"same text"}

    store.delete("acme", "report.pdf")
    assert found(store, ASHA) == set()
    assert found(store, globex) == {"same text"}


def test_only_allowed_users_find_a_document(store: ChunkStore) -> None:
    store.save(chunks("private"), DocumentInfo(client="acme", allowed_users=("asha",)), "v1")
    store.save(chunks("open", source="open.pdf"), DocumentInfo(client="acme"), "v1")
    assert found(store, ASHA) == {"private", "open"}
    assert found(store, RAVI) == {"open"}


def test_saving_again_can_remove_a_users_access(store: ChunkStore) -> None:
    store.save(chunks("text"), DocumentInfo(client="acme"), "v1")
    store.save(chunks("text"), DocumentInfo(client="acme", allowed_users=("asha",)), "v1")
    assert found(store, RAVI) == set()


def test_access_is_applied_before_the_limit(store: ChunkStore) -> None:
    hidden = [f"secret {i}" for i in range(30)]
    store.save(chunks(*hidden), DocumentInfo(client="acme", allowed_users=("asha",)), "v1")
    store.save(chunks("open", source="open.pdf"), DocumentInfo(client="acme"), "v1")
    assert [d.page_content for d in store.search("secret 1", RAVI, limit=1)] == ["open"]


def test_chunk_without_access_details_is_hidden(store: ChunkStore, qdrant: QdrantClient) -> None:
    store.save(chunks("text"), DocumentInfo(client="acme"), "v1")
    point = qdrant.scroll("test")[0][0]
    metadata = {k: v for k, v in point.payload["metadata"].items() if k != "allowed_users"}
    qdrant.set_payload("test", {"metadata": metadata}, points=[point.id])
    assert found(store) == set()


def test_version_is_known_only_for_that_document(store: ChunkStore) -> None:
    store.save(chunks("one", "two"), DocumentInfo(client="acme"), "v1")
    assert store.has_version("acme", "report.pdf", "v1")
    assert not store.has_version("acme", "report.pdf", "v2")
    assert not store.has_version("acme", "other.pdf", "v1")
    assert not store.has_version("globex", "report.pdf", "v1")


def test_unfinished_save_does_not_count_as_stored(store: ChunkStore, qdrant: QdrantClient) -> None:
    store.save(chunks("one", "two"), DocumentInfo(client="acme"), "v1")
    qdrant.delete("test", [qdrant.scroll("test")[0][0].id])
    assert not store.has_version("acme", "report.pdf", "v1")


def test_leftover_old_chunks_do_not_count_as_stored(
    store: ChunkStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    store.save(chunks("old"), DocumentInfo(client="acme"), "v1")
    monkeypatch.setattr(ChunkStore, "_delete", lambda *_, **__: None)
    store.save(chunks("new"), DocumentInfo(client="acme"), "v2")
    assert not store.has_version("acme", "report.pdf", "v2")


@pytest.mark.parametrize(
    ("where", "expected"),
    [
        (SearchFilter(source="b.pdf"), {"b"}),
        (SearchFilter(doc_type="invoice"), {"b", "c"}),
        (SearchFilter(tags=("hr", "tax")), {"a", "c"}),
        (SearchFilter(doc_type="invoice", tags=("tax",)), {"c"}),
        (SearchFilter(uploaded_from=START + timedelta(days=1)), {"b", "c"}),
        (SearchFilter(uploaded_to=START + timedelta(days=1)), {"a", "b"}),
        (SearchFilter(source="missing.pdf"), set()),
    ],
)
def test_filters_narrow_the_search(
    store: ChunkStore, clock: Clock, where: SearchFilter, expected: set[str]
) -> None:
    details = [("a", "policy", ("hr",)), ("b", "invoice", ()), ("c", "invoice", ("tax", "q2"))]
    for day, (name, doc_type, tags) in enumerate(details):
        clock.time = START + timedelta(days=day)
        info = DocumentInfo(client="acme", doc_type=doc_type, tags=tags)
        store.save(chunks(name, source=f"{name}.pdf"), info, "v1")
    assert found(store, where=where) == expected


def test_reopening_keeps_the_data(qdrant: QdrantClient, store: ChunkStore) -> None:
    store.save(chunks("text"), DocumentInfo(client="acme"), "v1")
    again = ChunkStore(qdrant, "test", DeterministicFakeEmbedding(size=8), FakeSparse())
    assert found(again) == {"text"}


def test_model_with_another_vector_size_is_rejected(
    qdrant: QdrantClient, store: ChunkStore
) -> None:
    with pytest.raises(StorageError):
        ChunkStore(qdrant, "test", DeterministicFakeEmbedding(size=9), FakeSparse())


@pytest.mark.filterwarnings("ignore:Failed to obtain server version")
def test_unreachable_server_is_reported() -> None:
    settings = Settings(qdrant_url="http://127.0.0.1:1")
    with pytest.raises(StorageError, match="cannot open"):
        open_store(settings, DeterministicFakeEmbedding(size=8), FakeSparse())


@pytest.mark.parametrize(
    "documents", [[], chunks("a") + chunks("b", source="b.pdf")], ids=["none", "two files"]
)
def test_save_needs_exactly_one_document(store: ChunkStore, documents: list[Document]) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        store.save(documents, DocumentInfo(client="acme"), "v1")


@pytest.mark.parametrize(
    "create",
    [
        lambda: DocumentInfo(client=" "),
        lambda: DocumentInfo(client="acme", allowed_users=()),
        lambda: DocumentInfo(client="acme", allowed_users=("asha", "")),
        lambda: Access(client="acme", user=""),
        lambda: SearchFilter(uploaded_from=datetime(2026, 1, 1)),  # noqa: DTZ001
    ],
    ids=["blank client", "no users", "blank user", "blank searcher", "date without timezone"],
)
def test_unsafe_details_are_rejected(create: Callable[[], object]) -> None:
    with pytest.raises(ValidationError):
        create()


def test_list_has_each_document_once(store: ChunkStore) -> None:
    info = DocumentInfo(client="acme", doc_type="policy", tags=("hr",))
    store.save(chunks("one", "two", "three"), info, "v1")
    store.save(chunks("new", "two"), info, "v2")
    store.save(
        chunks("one", source="b.pdf"), DocumentInfo(client="acme", allowed_users=("ravi",)), "v1"
    )
    everything, after = store.list_client("acme", SearchFilter(), limit=10)
    by_name = {document.source: document for document in everything}
    assert (len(everything), after) == (2, None)
    assert by_name["report.pdf"].passages == 2
    assert by_name["report.pdf"].uploaded_at == START
    assert by_name["report.pdf"].allowed_users is None
    assert by_name["b.pdf"].allowed_users == ("ravi",)
    readable, _ = store.list_readable(ASHA, SearchFilter(), limit=10)
    assert [document.source for document in readable] == ["report.pdf"]
