"""Uses the real models. Run with `make test-integration`."""

from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant.sparse_embeddings import SparseEmbeddings

from docmind.config import Settings
from docmind.embeddings import load_embeddings
from docmind.ingestion.chunker import Chunker, load_token_counter

SETTINGS = Settings(_env_file=None, data_dir=Path(__file__).parents[2] / "data")


@pytest.fixture(scope="module")
def models() -> tuple[Embeddings, SparseEmbeddings]:
    return load_embeddings(SETTINGS)


def test_dense_finds_meaning_without_shared_words(
    models: tuple[Embeddings, SparseEmbeddings],
) -> None:
    dense, _ = models
    right, wrong = dense.embed_documents(
        [
            "Customers can send items back and get their money within 30 days.",
            "Employees carry over five days of annual leave each year.",
        ]
    )
    question = dense.embed_query("What is the refund window?")

    def score(vector: list[float]) -> float:
        return sum(a * b for a, b in zip(question, vector, strict=True))

    assert score(right) > score(wrong)


def test_sparse_finds_exact_codes(models: tuple[Embeddings, SparseEmbeddings]) -> None:
    _, sparse = models
    right, wrong = sparse.embed_documents(
        [
            "Error 4021 means the payment card expired.",
            "Error 4022 means the payment card was blocked.",
        ]
    )
    question = set(sparse.embed_query("What does error 4021 mean?").indices)
    assert len(question & set(right.indices)) > len(question & set(wrong.indices))


def test_chunks_with_long_headings_fit_the_model() -> None:
    """Anything past the model's limit would be left out of search without a warning."""
    count = load_token_counter(SETTINGS.embedding_model)
    chunker = Chunker(
        count, SETTINGS.chunk_size, SETTINGS.chunk_overlap_percent, SETTINGS.heading_room
    )
    metadata = {"source": "a.docx", "content_hash": "hash", "heading": "#" * 1000}
    chunks = chunker.transform_documents([Document("data " * 2000, metadata=metadata)])
    sizes = [count(chunk.page_content) for chunk in chunks]

    markers = 2
    assert max(sizes) + markers == SETTINGS.embedding_max_tokens
