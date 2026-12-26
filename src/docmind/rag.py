"""Answers a question from the documents a user may read."""

from collections.abc import Sequence

from docmind.config import Settings
from docmind.domain import Access, Answer, SearchFilter, Turn
from docmind.generation.generator import Generator, load_generator
from docmind.index import ChunkStore
from docmind.query.rewrite import Rewriter, load_rewriter
from docmind.retrieval.retriever import Retriever, open_retriever


class RagService:
    def __init__(self, retriever: Retriever, rewriter: Rewriter, generator: Generator) -> None:
        self._retriever = retriever
        self._rewriter = rewriter
        self._generator = generator

    def ask(
        self,
        question: str,
        access: Access,
        where: SearchFilter | None = None,
        history: Sequence[Turn] = (),
    ) -> Answer:
        """`history` only helps to understand the question. It is never a source."""
        full = self._rewriter.rewrite(question, history)
        answer = self._generator.answer(full, self._retriever.search(full, access, where))
        return answer.model_copy(update={"question": full}) if history else answer


def build_service(settings: Settings, store: ChunkStore | None = None) -> RagService:
    # The answer model first, so a missing key is reported before the slow models load.
    rewriter, generator = load_rewriter(settings), load_generator(settings)
    return RagService(open_retriever(settings, store), rewriter, generator)
