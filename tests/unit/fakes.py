"""Stand-ins for the models, so unit tests stay fast and offline."""

import re
from typing import Any

from langchain_qdrant import SparseVector
from langchain_qdrant.sparse_embeddings import SparseEmbeddings

from docmind.domain import ModelAnswer, Quote, Statement


class FakeSparse(SparseEmbeddings):
    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> SparseVector:
        ids = sorted({int.from_bytes(w.encode()[:3], "big") for w in text.lower().split()})
        return SparseVector(indices=ids, values=[1.0] * len(ids))


def supported_answer(messages: list[Any], text: str = "Yes.", found: bool = True) -> ModelAnswer:
    """What a careful model would return: it quotes the whole first source."""
    first = re.search(r'<source id="1".*?>\n(.*?)\n</source>', messages[1].content, re.DOTALL)
    assert first
    statement = Statement(text=text, quotes=[Quote(source=1, quote=first[1])])
    return ModelAnswer(found=found, statements=[statement], partial=False, confidence="high")
