"""Plain data types shared across stages. Values are checked when they are created."""

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
# An empty list is rejected as a likely mistake. Use None for everyone.
Users = Annotated[tuple[Name, ...], Field(min_length=1)]


class _Value(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Role(StrEnum):
    READER = "reader"
    # Can also add, replace and delete any document of the client.
    EDITOR = "editor"
    # Can ask, manage clients and users, and delete the documents of every client. For whoever
    # runs DocMind.
    ADMIN = "admin"


class DocumentInfo(_Value):
    """What the uploader says about a document."""

    client: Name
    # None means everyone in the client.
    allowed_users: Users | None = None
    doc_type: Name | None = None
    tags: tuple[Name, ...] = ()


class Access(_Value):
    """Who is searching. The caller must already have verified this identity."""

    client: Name
    user: Name


class SearchFilter(_Value):
    """Optional limits on a search. Every one that is set must match."""

    source: Name | None = None
    doc_type: Name | None = None
    # Matches documents that have at least one of these.
    tags: tuple[Name, ...] = ()
    # Both ends are included.
    uploaded_from: AwareDatetime | None = None
    uploaded_to: AwareDatetime | None = None


class StoredDocument(_Value):
    """A document as it is stored, without its text."""

    source: str
    doc_type: str | None
    tags: tuple[str, ...]
    uploaded_at: AwareDatetime
    passages: int
    # None means everyone in the client.
    allowed_users: tuple[str, ...] | None


class Turn(_Value):
    """An earlier question and its answer, as the caller remembers them. Not checked."""

    # When the reply had a `question`, send that one, because it makes sense alone.
    question: Name
    # Empty when nothing was found.
    answer: str = ""


Confidence = Literal["high", "medium", "low"]


# What the answer model returns, before any check. Its rules are in prompts/answer.md.
# Not docstrings, because LangChain would send those to the model.
class Quote(BaseModel):
    source: int
    quote: str


class Statement(BaseModel):
    text: str
    quotes: list[Quote]


class ModelAnswer(BaseModel):
    found: bool
    statements: list[Statement]
    partial: bool
    confidence: Confidence


class Citation(_Value):
    # The number used in `CheckedStatement.citations`.
    number: int
    source: str
    # Shown to people, such as `report.pdf, pages 2-3`.
    place: str
    # The words in the source that support the answer.
    quotes: tuple[str, ...]


class CheckedStatement(_Value):
    """One sentence of the answer, and the numbers of the citations that prove it."""

    text: str
    citations: tuple[int, ...]


class Answer(_Value):
    """A checked answer. When found, it has at least one statement and one citation."""

    found: bool
    # How a follow-up was understood. None when the question was searched as asked.
    question: str | None = None
    # In reading order. Joined with spaces, they are the whole answer.
    statements: tuple[CheckedStatement, ...] = ()
    # The documents answer only part of the question.
    partial: bool = False
    confidence: Confidence | None = None
    citations: tuple[Citation, ...] = ()

    @property
    def text(self) -> str:
        """The whole answer. Not part of the API's reply, which would then hold it twice."""
        return " ".join(statement.text for statement in self.statements)


NOT_FOUND = Answer(found=False)
