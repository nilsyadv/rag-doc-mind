from pathlib import Path

import pytest
from evals.ragbench import Group, Item, Result, _answer, is_good, numbers, read_items, result_of
from fakes import supported_answer
from httpx import ReadTimeout
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from docmind.domain import NOT_FOUND, Answer


def item(group: Group = "written", answer: str = "$ (1,240.5)") -> Item:
    return Item(id="1", group=group, question="How much?", answer=answer, document="a.pdf")


def said(text: str) -> Answer:
    return Answer(found=True, text=text, partial=False, confidence="high", citations=())


def test_numbers_ignore_how_they_are_written() -> None:
    assert numbers("$ (1,240,914) and +3.6%, or 20.0") == {1240914, 3.6, 20}


@pytest.mark.parametrize(
    ("group", "answer", "expected"),
    [
        ("written", said("It was -1,240.50. [1]"), Result.RIGHT),
        ("written", said("It was 1,240. [1]"), Result.WRONG),
        ("written", NOT_FOUND, Result.NOT_FOUND),
        ("calculated", said("It was 1,240.5."), Result.RIGHT),
        ("not_loaded", said("It was 1,240.5."), Result.WRONG),
        ("not_loaded", NOT_FOUND, Result.NOT_FOUND),
    ],
)
def test_result_depends_on_the_group(group: Group, answer: Answer, expected: Result) -> None:
    assert result_of(item(group), answer) == expected


def test_source_number_is_not_an_answer() -> None:
    assert result_of(item(answer="3"), said("It was 7. [3]")) == Result.WRONG


@pytest.mark.parametrize(
    ("group", "result", "good"),
    [
        ("written", Result.RIGHT, True),
        ("written", Result.NOT_FOUND, False),
        ("calculated", Result.NOT_FOUND, True),
        ("calculated", Result.WRONG, False),
        ("not_loaded", Result.NOT_FOUND, True),
        ("not_loaded", Result.WRONG, False),
    ],
)
def test_not_found_is_good_only_when_nothing_is_written(
    group: Group, result: Result, good: bool
) -> None:
    assert is_good({"group": group, "result": result}) is good


def test_everything_a_judge_needs_is_stored() -> None:
    chunks = [Document("Sales were 1,240.5 in 2019.", metadata={"source": "a.pdf"})]
    reply = {"raw": AIMessage("as written")}
    model = RunnableLambda(lambda m: reply | {"parsed": supported_answer(m, "Sales: 1,240.5.")})
    row = _answer(model, item(), chunks)
    assert row["result"] == Result.RIGHT
    assert row["actual"] == "Sales: 1,240.5. [1]"
    assert row["model_reply"] == "as written"
    assert row["sources"] == [{"document": "a.pdf", "text": "Sales were 1,240.5 in 2019."}]
    assert row["citations"][0]["quotes"] == ["Sales were 1,240.5 in 2019."]


def test_no_reply_is_not_a_wrong_answer() -> None:
    def slow(_: object) -> None:
        raise ReadTimeout("slow")

    chunks = [Document("Some text.", metadata={"source": "a.pdf"})]
    row = _answer(RunnableLambda(slow), item(), chunks, pause=lambda _: None)
    assert row["result"] == Result.NO_REPLY


def test_questions_match_the_documents() -> None:
    names = Path(__file__).parents[2] / "evals/datasets/ragbench_documents.txt"
    loaded = set(names.read_text().split())
    items = read_items()
    assert len({one.id for one in items}) == len(items) == 30
    for one in items:
        assert (one.document in loaded) == (one.group != "not_loaded")
