"""Answers a question from the documents a user may read."""

from docmind.config import Settings
from docmind.domain import Access, Answer, SearchFilter
from docmind.generation.generator import Generator, load_generator
from docmind.index import ChunkStore
from docmind.retrieval.retriever import Retriever, open_retriever


class RagService:
    def __init__(self, retriever: Retriever, generator: Generator) -> None:
        self._retriever = retriever
        self._generator = generator

    def ask(self, question: str, access: Access, where: SearchFilter | None = None) -> Answer:
        return self._generator.answer(question, self._retriever.search(question, access, where))


def build_service(settings: Settings, store: ChunkStore | None = None) -> RagService:
    # The generator first, so a missing key is reported before the slow models load.
    generator = load_generator(settings)
    return RagService(open_retriever(settings, store), generator)
