import argparse
from pathlib import Path
from typing import Any

import httpx
import pytest
from evals.metrics import Question, Verdict, judge, mrr, rank_of, recall_at
from evals.run import (
    NO_REPLY,
    EvalError,
    _answer,
    _print_answers,
    _range,
    _without_follow_ups,
    check_places,
    read_questions,
)
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

from docmind.domain import (
    NOT_FOUND,
    Answer,
    CheckedStatement,
    Citation,
    ModelAnswer,
    Quote,
    Statement,
    Turn,
)
from docmind.generation.generator import Generator

REFUNDS = Document("", metadata={"source": "a.docx", "heading": "Refunds"})
LEAVE = Document("", metadata={"source": "a.docx", "heading": "Leave"})
PAGES = Document("", metadata={"source": "b.pdf", "page_start": 2, "page_end": 3})


def question(**place: Any) -> Question:
    return Question(question="why?", **place)


@pytest.mark.parametrize(
    ("place", "expected"),
    [
        ({"source": "a.docx", "heading": "Leave"}, 2),
        ({"source": "a.docx"}, 1),
        ({"source": "b.pdf", "page": 2}, 3),
        ({"source": "b.pdf", "page": 3}, 3),
        ({"source": "b.pdf", "page": 4}, None),
        ({"source": "a.docx", "page": 2}, None),
        ({"source": "c.txt"}, None),
        ({"source": None}, None),
    ],
)
def test_rank_is_the_first_chunk_with_the_place(place: dict[str, Any], expected: int) -> None:
    assert rank_of(question(**place), [REFUNDS, LEAVE, PAGES]) == expected


def test_search_scores() -> None:
    ranks = [1, 2, 6, None]
    assert recall_at(1, ranks) == 0.25
    assert recall_at(5, ranks) == 0.5
    assert recall_at(20, ranks) == 0.75
    assert mrr(ranks) == pytest.approx((1 + 1 / 2 + 1 / 6) / 4)
    assert recall_at(5, []) == mrr([]) == 0


def answer(text: str, number: int) -> Answer:
    citation = Citation(number=number, source="a.docx", place="a.docx", quotes=())
    return Answer(
        found=True,
        statements=(CheckedStatement(text=text, citations=(number,)),),
        confidence="high",
        citations=(citation,),
    )


ANSWERABLE = question(source="a.docx", heading="Refunds", must_include=("30 days",))


@pytest.mark.parametrize(
    ("asked", "given", "chunks", "expected"),
    [
        (ANSWERABLE, answer("Within 30\n DAYS. [1]", 1), [REFUNDS, LEAVE], Verdict.RIGHT),
        (ANSWERABLE, answer("Within a month. [1]", 1), [REFUNDS], Verdict.WORDS_MISSING),
        (ANSWERABLE, answer("30 days. [2]", 2), [REFUNDS, LEAVE], Verdict.WRONG_CITATION),
        (ANSWERABLE, answer("30 days. [1]", 1), [LEAVE], Verdict.SEARCH_MISSED),
        (ANSWERABLE, NOT_FOUND, [REFUNDS], Verdict.WRONGLY_NOT_FOUND),
        (ANSWERABLE, NOT_FOUND, [], Verdict.SEARCH_MISSED),
        (question(source=None), NOT_FOUND, [LEAVE], Verdict.RIGHT),
        (question(source=None), answer("Yes. [1]", 1), [LEAVE], Verdict.WRONGLY_ANSWERED),
    ],
)
def test_verdict_names_the_part_that_failed(
    asked: Question, given: Answer, chunks: list[Document], expected: Verdict
) -> None:
    assert judge(asked, given, chunks) is expected


def test_question_without_an_answer_cannot_name_a_place() -> None:
    with pytest.raises(ValidationError):
        question(source=None, page=2)


@pytest.mark.parametrize(
    ("lines", "message"),
    [
        ('{"question": "a", "source": "a.txt"}\n{"question": "b"}', "line 2: source"),
        ('{"question": "a", "source": "a.txt", "pge": 2}', "line 1: pge"),
        ("not json", "line 1"),
        ("", "no questions with an answer"),
        ('{"question": "a", "source": null}', "no questions with an answer"),
    ],
)
def test_mistakes_in_the_question_file_are_located(
    tmp_path: Path, lines: str, message: str
) -> None:
    path = tmp_path / "questions.jsonl"
    path.write_text(lines)
    with pytest.raises(EvalError, match=message):
        read_questions(path)


def test_place_that_does_not_exist_is_reported(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("Text.")
    files = {"a.txt": tmp_path / "a.txt"}
    check_places([question(source="a.txt"), question(source=None)], files)
    for wrong in ({"source": "b.txt"}, {"source": "a.txt", "page": 1}):
        with pytest.raises(EvalError, match="no such place"):
            check_places([question(**wrong)], files)


def test_follow_ups_are_left_out_without_the_answer_model() -> None:
    follow_up = question(source="a.txt", history=[Turn(question="Before?")])
    assert _without_follow_ups([question(source="a.txt"), follow_up]) == [question(source="a.txt")]
    with pytest.raises(EvalError, match="eval-answers"):
        _without_follow_ups([question(source=None), follow_up])


def test_example_is_valid() -> None:
    example = Path(__file__).parents[2] / "evals" / "example"
    documents = example / "documents"
    files = {path.name: path for path in documents.iterdir()}
    check_places(read_questions(example / "questions.jsonl"), files)


def test_only_takes_a_range_counted_from_one() -> None:
    assert list(range(1, 25))[_range("1-12")] == list(range(1, 13))
    assert list(range(1, 25))[_range("13-24")] == list(range(13, 25))
    for wrong in ("0-3", "5-2", "4", "a-b", ""):
        with pytest.raises(argparse.ArgumentTypeError):
            _range(wrong)


def asked(reply: ModelAnswer | Exception) -> dict[str, Any]:
    def model(_messages: Any) -> dict[str, Any]:
        if isinstance(reply, Exception):
            raise reply
        return {"raw": AIMessage(""), "parsed": reply, "parsing_error": None}

    chunk = Document(
        "Return items within 30 days.", metadata={"source": "a.docx", "heading": "Refunds"}
    )
    return _answer(
        Generator(RunnableLambda(model), pause=lambda _seconds: None), ANSWERABLE, [chunk]
    )


def model_answer(text: str) -> ModelAnswer:
    statement = Statement(text=text, quotes=[Quote(source=1, quote="within 30 days")])
    return ModelAnswer(found=True, statements=[statement], partial=False, confidence="high")


def test_an_answer_our_check_rejected_says_why() -> None:
    right = asked(model_answer("Within 30 days."))
    assert (right["verdict"], right["rejected"]) == (Verdict.RIGHT, None)
    wrong = asked(model_answer("Within 90 days."))
    assert wrong["verdict"] == Verdict.WRONGLY_NOT_FOUND
    assert wrong["rejected"] == "number not in quote"


def test_no_reply_is_not_scored(capsys: pytest.CaptureFixture[str]) -> None:
    right, silent = asked(model_answer("Within 30 days.")), asked(httpx.ReadTimeout("slow"))
    assert silent["verdict"] == NO_REPLY
    _print_answers([right, silent])
    printed = capsys.readouterr().out
    assert "not scored: 1 of 2" in printed
    assert "(1 of 1)" in printed
    assert "Wrong answers" not in printed
