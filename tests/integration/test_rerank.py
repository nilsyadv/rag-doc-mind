"""Uses the real model. Run with `make test-integration`."""

from pathlib import Path

import pytest
from langchain_core.documents import Document

from docmind.config import Settings
from docmind.retrieval.rerank import Reranker, load_reranker

PASSAGES = [
    "Refund policy\nItems can be sent back within 30 days of delivery.",
    "Annual leave\nEmployees receive 25 days of paid leave per year.",
    "The supplier is liable for direct damages up to the fees paid in the previous 12 months.",
]


@pytest.fixture(scope="module")
def reranker() -> Reranker:
    data_dir = Path(__file__).parents[2] / "data"
    return load_reranker(Settings(_env_file=None, data_dir=data_dir))


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("can I return something I bought?", PASSAGES[0]),
        ("how many holidays do I get?", PASSAGES[1]),
        ("maximum liability of the vendor", PASSAGES[2]),
    ],
)
def test_the_chunk_that_answers_comes_first(
    reranker: Reranker, question: str, expected: str
) -> None:
    kept = reranker.compress_documents([Document(text) for text in PASSAGES], question)
    assert kept[0].page_content == expected


def test_unrelated_question_keeps_nothing(reranker: Reranker) -> None:
    documents = [Document(text) for text in PASSAGES]
    assert reranker.compress_documents(documents, "what is the capital of France?") == []
