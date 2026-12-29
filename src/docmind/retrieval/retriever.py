"""Finds the chunks that answer a question: a wide search, then a strict rerank."""

from langchain_core.documents import BaseDocumentCompressor, Document

from docmind.config import Settings
from docmind.domain import Access, SearchFilter
from docmind.embeddings import load_embeddings
from docmind.errors import RetrievalError
from docmind.index import ChunkStore, open_store
from docmind.logging import step
from docmind.retrieval.rerank import load_reranker


class Retriever:
    def __init__(
        self, store: ChunkStore, reranker: BaseDocumentCompressor, candidates: int
    ) -> None:
        self._store = store
        self._reranker = reranker
        self._candidates = candidates

    def search(
        self, question: str, access: Access, where: SearchFilter | None = None
    ) -> list[Document]:
        """Best first. Empty when no document this user may read is relevant."""
        if not question.strip():
            raise RetrievalError("the question is empty")
        with step("search") as result:
            found = self._store.search(question, access, self._candidates, where)
            result["passages"] = len(found)
        with step("rerank") as result:
            best = list(self._reranker.compress_documents(found, question))
            result["passages"] = len(best)
        return best


def open_retriever(settings: Settings, store: ChunkStore | None = None) -> Retriever:
    store = store or open_store(settings, *load_embeddings(settings))
    return Retriever(store, load_reranker(settings), settings.retrieve_k)
