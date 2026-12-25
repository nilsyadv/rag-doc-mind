from pathlib import Path

import pytest
from fakes import FakeSparse
from langchain_core.embeddings import DeterministicFakeEmbedding
from qdrant_client import QdrantClient

from docmind.domain import Access, DocumentInfo
from docmind.errors import IngestionError
from docmind.index import ChunkStore
from docmind.ingestion import pipeline as pipeline_module
from docmind.ingestion.chunker import Chunker
from docmind.ingestion.pipeline import IngestPipeline, Outcome

pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")

ACME = DocumentInfo(client="acme")
ASHA = Access(client="acme", user="asha")


@pytest.fixture
def store() -> ChunkStore:
    dense = DeterministicFakeEmbedding(size=8)
    return ChunkStore(QdrantClient(":memory:"), "test", dense, FakeSparse())


def make_pipeline(store: ChunkStore, size: int = 50, overlap: int = 20) -> IngestPipeline:
    return IngestPipeline(Chunker(lambda t: len(t.split()), size, overlap, 0), store)


@pytest.fixture
def pipeline(store: ChunkStore) -> IngestPipeline:
    return make_pipeline(store)


@pytest.fixture
def file(tmp_path: Path) -> Path:
    path = tmp_path / "note.txt"
    path.write_text("First version.")
    return path


def texts(store: ChunkStore) -> list[str]:
    return [d.page_content for d in store.search("anything", ASHA, limit=50)]


def test_file_is_saved_then_skipped(
    pipeline: IngestPipeline, store: ChunkStore, file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert pipeline.ingest_file(file, ACME) is Outcome.SAVED
    assert texts(store) == ["First version."]

    def fail(*_: object) -> None:
        raise AssertionError("an unchanged file must not be loaded again")

    monkeypatch.setattr(pipeline_module, "load_file", fail)
    assert pipeline.ingest_file(file, ACME) is Outcome.UNCHANGED


def test_changed_content_replaces_the_old(
    pipeline: IngestPipeline, store: ChunkStore, file: Path
) -> None:
    pipeline.ingest_file(file, ACME)
    file.write_text("Second version.")
    assert pipeline.ingest_file(file, ACME) is Outcome.SAVED
    assert texts(store) == ["Second version."]


@pytest.mark.parametrize(
    "changed",
    [
        DocumentInfo(client="acme", allowed_users=("asha",)),
        DocumentInfo(client="acme", doc_type="policy"),
        DocumentInfo(client="acme", tags=("hr",)),
        DocumentInfo(client="globex"),
    ],
)
def test_changed_details_save_the_file_again(
    pipeline: IngestPipeline, file: Path, changed: DocumentInfo
) -> None:
    pipeline.ingest_file(file, ACME)
    assert pipeline.ingest_file(file, changed) is Outcome.SAVED
    assert pipeline.ingest_file(file, changed) is Outcome.UNCHANGED


def test_order_of_users_and_tags_does_not_matter(pipeline: IngestPipeline, file: Path) -> None:
    first = DocumentInfo(client="acme", allowed_users=("a", "b"), tags=("x", "y"))
    second = DocumentInfo(client="acme", allowed_users=("b", "a"), tags=("y", "x"))
    pipeline.ingest_file(file, first)
    assert pipeline.ingest_file(file, second) is Outcome.UNCHANGED


@pytest.mark.parametrize(("size", "overlap"), [(60, 20), (50, 10)])
def test_changed_chunk_settings_save_the_file_again(
    store: ChunkStore, pipeline: IngestPipeline, file: Path, size: int, overlap: int
) -> None:
    pipeline.ingest_file(file, ACME)
    assert make_pipeline(store, size, overlap).ingest_file(file, ACME) is Outcome.SAVED


def test_text_is_saved_then_skipped(pipeline: IngestPipeline, store: ChunkStore) -> None:
    assert pipeline.ingest_text("A long paragraph.", " my note ", ACME) is Outcome.SAVED
    assert pipeline.ingest_text("A long paragraph.", "my note", ACME) is Outcome.UNCHANGED
    assert store.search("x", ASHA, limit=1)[0].metadata["source"] == "my note"


def test_unreadable_new_version_keeps_the_old(
    pipeline: IngestPipeline, store: ChunkStore, file: Path
) -> None:
    pipeline.ingest_file(file, ACME)
    file.write_bytes(b"\xff\xfe\xff")
    with pytest.raises(IngestionError):
        pipeline.ingest_file(file, ACME)
    assert texts(store) == ["First version."]


def test_missing_file_is_reported(pipeline: IngestPipeline, tmp_path: Path) -> None:
    with pytest.raises(IngestionError, match=r"gone\.pdf: cannot open file"):
        pipeline.ingest_file(tmp_path / "gone.pdf", ACME)
