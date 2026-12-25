from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

from docmind import embeddings
from docmind.config import Settings
from docmind.embeddings import FastEmbedDense, load_embeddings
from docmind.errors import EmbeddingError


class FakeModel:
    """Encodes a text as its length, and marks questions with a different second value."""

    def embed(self, texts: list[str], batch_size: int) -> Iterator[Any]:
        return (np.array([len(text), 1], dtype=np.float32) for text in texts)

    def query_embed(self, text: str) -> Iterator[Any]:
        return iter([np.array([len(text), 2], dtype=np.float32)])


def test_dense_keeps_order_and_treats_questions_separately() -> None:
    dense = FastEmbedDense(FakeModel())  # type: ignore[arg-type]
    assert dense.embed_documents(["abc", "abcde"]) == [[3.0, 1.0], [5.0, 1.0]]
    assert dense.embed_documents([]) == []
    assert dense.embed_query("why") == [3.0, 2.0]


def test_models_come_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded: list[tuple[str, str]] = []
    for name in ("TextEmbedding", "FastEmbedSparse"):
        monkeypatch.setattr(
            embeddings, name, lambda model, cache_dir, **_: loaded.append((model, cache_dir))
        )
    load_embeddings(Settings(embedding_model="dense/x", sparse_model="sparse/y"))
    assert loaded == [("dense/x", "data/models"), ("sparse/y", "data/models")]


def test_unknown_model_is_reported() -> None:
    with pytest.raises(EmbeddingError, match="no/such-model"):
        load_embeddings(Settings(embedding_model="no/such-model"))
