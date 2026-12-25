"""Embedding models behind LangChain's interfaces. They run locally, so no text is sent out."""

from fastembed import TextEmbedding
from langchain_core.embeddings import Embeddings
from langchain_qdrant import FastEmbedSparse
from langchain_qdrant.sparse_embeddings import SparseEmbeddings

from docmind.config import Settings
from docmind.errors import EmbeddingError

# The library default of 256 uses far more memory and is no faster on a CPU.
_BATCH_SIZE = 32


class FastEmbedDense(Embeddings):
    """LangChain's own fastembed class is in langchain-community, which is being retired."""

    def __init__(self, model: TextEmbedding) -> None:
        self._model = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(texts, batch_size=_BATCH_SIZE)]

    def embed_query(self, text: str) -> list[float]:
        # Some models treat a question differently from a passage.
        vector: list[float] = next(iter(self._model.query_embed(text))).tolist()
        return vector


def load_embeddings(settings: Settings) -> tuple[Embeddings, SparseEmbeddings]:
    """Load the dense and keyword models. They are downloaded once, on first use."""
    cache_dir = str(settings.models_dir)
    try:
        dense = FastEmbedDense(TextEmbedding(settings.embedding_model, cache_dir=cache_dir))
        sparse = FastEmbedSparse(settings.sparse_model, batch_size=_BATCH_SIZE, cache_dir=cache_dir)
    except Exception as err:  # download, disk and model errors share no base class
        raise EmbeddingError(
            f"cannot load embedding models {settings.embedding_model}, {settings.sparse_model}"
        ) from err
    return dense, sparse
