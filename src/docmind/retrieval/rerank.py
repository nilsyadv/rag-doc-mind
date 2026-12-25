"""Scores how well each chunk answers the question, and keeps only the good ones."""

import math
from collections.abc import Callable, Iterable, Sequence

from fastembed.rerank.cross_encoder import TextCrossEncoder
from langchain_core.callbacks import Callbacks
from langchain_core.documents import BaseDocumentCompressor, Document

from docmind.config import Settings
from docmind.errors import RetrievalError


class Reranker(BaseDocumentCompressor):
    """Adds `relevance`, from 0 to 1, to the metadata of the chunks it keeps."""

    # Raw model scores, one per text in the same order. Higher is better.
    score: Callable[[str, list[str]], Iterable[float]]
    min_relevance: float
    limit: int

    def compress_documents(
        self, documents: Sequence[Document], query: str, callbacks: Callbacks = None
    ) -> list[Document]:
        """Best first. Empty when nothing is relevant enough."""
        if not documents:
            return []
        raw_scores = self.score(query, [document.page_content for document in documents])
        scored = [
            document.model_copy(
                update={"metadata": {**document.metadata, "relevance": _zero_to_one(raw)}}
            )
            for document, raw in zip(documents, raw_scores, strict=True)
        ]
        relevant = [d for d in scored if d.metadata["relevance"] >= self.min_relevance]
        relevant.sort(key=lambda document: document.metadata["relevance"], reverse=True)
        return relevant[: self.limit]


def load_reranker(settings: Settings) -> Reranker:
    """The model runs locally. It is downloaded once, on first use."""
    try:
        model = TextCrossEncoder(settings.rerank_model, cache_dir=str(settings.models_dir))
    except Exception as err:  # download, disk and model errors share no base class
        raise RetrievalError(f"cannot load rerank model {settings.rerank_model}") from err
    return Reranker(
        score=model.rerank, min_relevance=settings.min_relevance, limit=settings.final_k
    )


def _zero_to_one(raw: float) -> float:
    return 1 / (1 + math.exp(-raw))
