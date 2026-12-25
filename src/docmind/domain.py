"""Plain data types shared across stages. Values are checked when they are created."""

from typing import Annotated

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class _Value(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class DocumentInfo(_Value):
    """What the uploader says about a document."""

    client: Name
    # None means everyone in the client. An empty list is rejected as a likely mistake.
    allowed_users: Annotated[tuple[Name, ...], Field(min_length=1)] | None = None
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
