from typing import Any

import pytest
from fakes import FakeSparse
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from qdrant_client import QdrantClient

from docmind.domain import NOT_FOUND, Access, DocumentInfo, ModelAnswer, SearchFilter
from docmind.generation.generator import Generator
from docmind.index import ChunkStore
from docmind.query.rewrite import Rewriter
from docmind.rag import RagService
from docmind.retrieval.rerank import Reranker
from docmind.retrieval.retriever import Retriever

pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")


def test_only_chunks_the_user_may_read_reach_the_model() -> None:
    store = ChunkStore(
        QdrantClient(":memory:"), "test", DeterministicFakeEmbedding(size=8), FakeSparse()
    )
    for name, users in (("open.pdf", None), ("private.pdf", ("asha",))):
        chunk = Document(f"text of {name}", id=name, metadata={"source": name})
        store.save([chunk], DocumentInfo(client="acme", allowed_users=users), "v1")
    sent: list[str] = []

    def model(messages: list[Any]) -> dict[str, Any]:
        sent.append(messages[1].content)
        parsed = ModelAnswer(found=True, answer="Yes. [1]", confidence="high", citations=[1])
        return {"raw": AIMessage(""), "parsed": parsed}

    reranker = Reranker(score=lambda _, texts: [1.0] * len(texts), min_relevance=0, limit=5)
    service = RagService(
        Retriever(store, reranker, 20),
        Rewriter(RunnableLambda(model)),
        Generator(RunnableLambda(model)),
    )

    ravi = Access(client="acme", user="ravi")
    assert [c.source for c in service.ask("why?", ravi).citations] == ["open.pdf"]
    assert "private" not in sent[0]
    assert service.ask("why?", ravi, SearchFilter(source="private.pdf")) == NOT_FOUND
    assert len(sent) == 1
