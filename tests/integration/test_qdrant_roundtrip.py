"""Real files, models and Qdrant server. Run `make up`, then `make test-integration`."""

import uuid
from collections.abc import Iterator
from pathlib import Path

import docx
import pytest
from qdrant_client import QdrantClient

from docmind.cli import main
from docmind.config import Settings
from docmind.domain import Access, DocumentInfo, SearchFilter
from docmind.embeddings import load_embeddings
from docmind.index import ChunkStore, open_store
from docmind.ingestion.chunker import Chunker, load_token_counter
from docmind.ingestion.loader import load_file, load_text


@pytest.fixture(scope="module")
def settings() -> Settings:
    data_dir = Path(__file__).parents[2] / "data"
    # A collection of its own, so real documents are never touched.
    return Settings(_env_file=None, data_dir=data_dir, qdrant_collection=f"test-{uuid.uuid4()}")


@pytest.fixture(scope="module")
def store(settings: Settings) -> Iterator[ChunkStore]:
    yield open_store(settings, *load_embeddings(settings))
    QdrantClient(location=settings.qdrant_url).delete_collection(settings.collection_name)


def test_documents_are_found_only_by_people_with_access(
    settings: Settings, store: ChunkStore, tmp_path: Path
) -> None:
    policy = docx.Document()
    policy.add_heading("Refund policy", level=1)
    policy.add_paragraph("Items can be sent back within 30 days.")
    policy.save(str(tmp_path / "policy.docx"))
    chunker = Chunker(
        load_token_counter(settings.embedding_model),
        settings.chunk_size,
        settings.chunk_overlap_percent,
        settings.heading_room,
    )

    shared = DocumentInfo(client="acme", doc_type="policy", tags=("sales",))
    store.save(chunker.transform_documents(load_file(tmp_path / "policy.docx")), shared, "v1")
    private = DocumentInfo(client="acme", allowed_users=("asha",))
    note = load_text("Error 4021 means the payment card expired.", "support note")
    store.save(chunker.transform_documents(note), private, "v1")

    asha, ravi = Access(client="acme", user="asha"), Access(client="acme", user="ravi")
    by_meaning = store.search("How long do I have to return something?", ravi, limit=5)
    assert [d.metadata["heading"] for d in by_meaning] == ["Refund policy"]
    by_word = store.search("error 4021", asha, limit=5)
    assert by_word[0].metadata["source"] == "support note"
    assert store.search("refund", Access(client="globex", user="asha"), limit=5) == []
    assert len(store.search("refund", asha, limit=5, where=SearchFilter(tags=("sales",)))) == 1

    store.delete("acme", "support note")
    assert {d.metadata["source"] for d in store.search("error", asha, limit=5)} == {"policy.docx"}


def test_filtered_fields_are_indexed(settings: Settings, store: ChunkStore) -> None:
    client = QdrantClient(location=settings.qdrant_url)
    schema = client.get_collection(settings.collection_name).payload_schema
    fields = ("client", "allowed_users", "source", "doc_type", "tags", "uploaded_at")
    assert set(schema) == {f"metadata.{name}" for name in fields}


def test_ingest_command_saves_once(
    settings: Settings,
    store: ChunkStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("DOCMIND_DATA_DIR", str(settings.data_dir))
    monkeypatch.setenv("DOCMIND_QDRANT_COLLECTION", settings.qdrant_collection)
    (tmp_path / "2025").mkdir()
    (tmp_path / "2025" / "leave.txt").write_text("Annual leave carries over up to five days.")
    command = ["ingest", str(tmp_path), "--client", "initech", "--user", "asha", "--tag", "hr"]

    assert main(command) == 0
    assert capsys.readouterr().out == "saved      2025/leave.txt\n"
    assert main(command) == 0
    assert capsys.readouterr().out == "unchanged  2025/leave.txt\n"

    question = "how many holidays can I carry over"
    asha, ravi = Access(client="initech", user="asha"), Access(client="initech", user="ravi")
    assert store.search(question, asha, limit=1)[0].metadata["source"] == "2025/leave.txt"
    assert store.search(question, ravi, limit=1) == []

    search = ["search", question, "--client", "initech", "--user"]
    assert main([*search, "asha"]) == 0
    assert "2025/leave.txt" in capsys.readouterr().out
    assert main([*search, "ravi"]) == 0
    assert capsys.readouterr().out == "nothing relevant found\n"
