"""Scores for search and answers. No models or network here, so the maths is easy to test."""

from collections.abc import Sequence
from enum import StrEnum
from typing import Self

from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict, Field, model_validator

from docmind.domain import Answer, Name, Turn


class Question(BaseModel):
    """One line of the question file."""

    # A misspelt field would otherwise be ignored and quietly change the scores.
    model_config = ConfigDict(frozen=True, extra="forbid")

    question: Name
    # Earlier turns, when the question is a follow-up. Needs the answer model.
    history: tuple[Turn, ...] = ()
    # Where the answer is. None means the documents do not answer the question.
    source: Name | None
    # For PDFs, and for DOCX. Text files have neither, so the whole file counts.
    page: int | None = Field(default=None, ge=1)
    heading: Name | None = None
    # Words a correct answer contains. Capitals and spacing do not matter.
    must_include: tuple[Name, ...] = ()

    @model_validator(mode="after")
    def _check_unanswerable(self) -> Self:
        if self.source is None and (self.page or self.heading or self.must_include):
            raise ValueError("a question without a source has no page, heading or must_include")
        return self

    def is_answered_by(self, chunk: Document) -> bool:
        place = chunk.metadata
        if self.source is None or place["source"] != self.source:
            return False
        if self.heading is not None and place.get("heading") != self.heading:
            return False
        if self.page is None:
            return True
        first, last = place.get("page_start"), place.get("page_end")
        return first is not None and last is not None and first <= self.page <= last


class Verdict(StrEnum):
    RIGHT = "right"
    SEARCH_MISSED = "search did not find the place"
    WRONGLY_NOT_FOUND = "said not found, but had the place"
    WRONGLY_ANSWERED = "answered, but the documents do not"
    WORDS_MISSING = "required words are missing"
    WRONG_CITATION = "cited another place"


def rank_of(question: Question, chunks: Sequence[Document]) -> int | None:
    """Position, from 1, of the first chunk that holds the answer."""
    return next((i for i, c in enumerate(chunks, start=1) if question.is_answered_by(c)), None)


def recall_at(limit: int, ranks: Sequence[int | None]) -> float:
    """Share of questions whose answer is among the first `limit` chunks."""
    return share([rank is not None and rank <= limit for rank in ranks])


def mrr(ranks: Sequence[int | None]) -> float:
    """Mean of 1/rank: 1.0 when the right chunk is always first, 0 when it is never found."""
    return sum(1 / rank for rank in ranks if rank is not None) / len(ranks) if ranks else 0.0


def share(results: Sequence[bool]) -> float:
    return sum(results) / len(results) if results else 0.0


def judge(question: Question, answer: Answer, chunks: Sequence[Document]) -> Verdict:
    """`chunks` are those the answer model was given, in the same order."""
    if question.source is None:
        return Verdict.WRONGLY_ANSWERED if answer.found else Verdict.RIGHT
    had_place = rank_of(question, chunks) is not None
    if not answer.found:
        return Verdict.WRONGLY_NOT_FOUND if had_place else Verdict.SEARCH_MISSED
    if not has_words(question, answer):
        return Verdict.WORDS_MISSING if had_place else Verdict.SEARCH_MISSED
    if not cites_place(question, answer, chunks):
        return Verdict.WRONG_CITATION if had_place else Verdict.SEARCH_MISSED
    return Verdict.RIGHT


def has_words(question: Question, answer: Answer) -> bool:
    text = _plain(answer.text)
    return all(_plain(words) in text for words in question.must_include)


def cites_place(question: Question, answer: Answer, chunks: Sequence[Document]) -> bool:
    return any(question.is_answered_by(chunks[c.number - 1]) for c in answer.citations)


def _plain(text: str) -> str:
    return " ".join(text.casefold().split())
