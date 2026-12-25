"""Plain data types shared across stages."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Section:
    """A piece of a document that a citation can point to."""

    text: str
    # Only PDFs have fixed pages. Word computes them when it renders the file.
    page: int | None = None
    heading: str | None = None


@dataclass(frozen=True)
class LoadedDocument:
    source: str
    content_hash: str
    sections: tuple[Section, ...]
