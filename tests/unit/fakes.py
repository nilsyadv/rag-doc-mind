"""Stand-ins for the embedding models, so unit tests stay fast and offline."""

from langchain_qdrant import SparseVector
from langchain_qdrant.sparse_embeddings import SparseEmbeddings


class FakeSparse(SparseEmbeddings):
    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> SparseVector:
        ids = sorted({int.from_bytes(w.encode()[:3], "big") for w in text.lower().split()})
        return SparseVector(indices=ids, values=[1.0] * len(ids))
