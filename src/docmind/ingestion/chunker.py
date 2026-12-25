"""Cut loaded documents into overlapping chunks that fit the embedding model.

Sizes are in the embedding model's tokens. The answer model plays no part here, so one
index serves any of them. LangChain's recursive splitter repeats only whole paragraphs, which
gave no overlap for long ones, so sentences are packed here instead.

Metadata: `source`, `content_hash` and `chunk_index` always, `heading` for DOCX, and
`page_start` with `page_end` for PDF.
"""

import re
import uuid
from bisect import bisect_right
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from itertools import groupby
from typing import Any

from langchain_core.documents import BaseDocumentTransformer, Document
from tokenizers import Tokenizer

from docmind.errors import IngestionError

TokenCounter = Callable[[str], int]

_NAMESPACE = uuid.UUID("6f1d2a3c-8b4e-4c55-9a77-1d2e3f4a5b6c")

# PDF text has a line break at the end of every printed line, so a single one does not
# end a sentence. A blank line does.
_SENTENCE_BREAK = re.compile(r"(?<=[.!?।])\s+|(?<=[。！？])|\n[^\S\n]*\n\s*")
# Tried in order when a sentence is too long. Lines come first to keep table rows whole.
_FALLBACK_BREAKS = (re.compile(r"\n\s*"), re.compile(r"\s+"))


@dataclass(frozen=True)
class _Span:
    start: int
    end: int
    tokens: int


@dataclass
class _Passage:
    """Text that chunks may flow through: a whole PDF, or one DOCX heading's content."""

    text: str
    heading: str | None = None
    page_starts: list[int] = field(default_factory=list)
    pages: list[int] = field(default_factory=list)

    def add_page(self, text: str, page: int) -> None:
        if self.text:
            self.text += "\n"
        self.page_starts.append(len(self.text))
        self.pages.append(page)
        self.text += text

    def metadata(self, start: int, end: int) -> dict[str, Any]:
        found: dict[str, Any] = {}
        if self.heading:
            found["heading"] = self.heading
        if self.pages:
            found["page_start"] = self._page_at(start)
            found["page_end"] = self._page_at(end - 1)
        return found

    def _page_at(self, offset: int) -> int:
        return self.pages[bisect_right(self.page_starts, offset) - 1]


def load_token_counter(model_name: str) -> TokenCounter:
    """Count tokens as the embedding model does. Downloads its vocabulary on first use."""
    try:
        tokenizer = Tokenizer.from_pretrained(model_name)
    except Exception as err:  # the library raises plain Exception for every failure
        raise IngestionError(f"cannot load tokenizer for {model_name}") from err
    # Published tokenizers often cut at the model limit, which would hide oversized text.
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)


class Chunker(BaseDocumentTransformer):
    def __init__(
        self, count_tokens: TokenCounter, size: int, overlap_percent: int, heading_room: int
    ) -> None:
        self._count = count_tokens
        self._size = size
        self._overlap = size * overlap_percent // 100
        self._heading_room = heading_room
        self.settings = (size, overlap_percent, heading_room)

    def transform_documents(self, documents: Sequence[Document], **_: Any) -> list[Document]:
        chunks: list[Document] = []
        for (source, content_hash), group in groupby(documents, _origin):
            pieces = (piece for passage in _passages(group) for piece in self._pieces(passage))
            for index, (text, metadata) in enumerate(pieces):
                chunks.append(
                    Document(
                        text,
                        id=_chunk_id(source, content_hash, index, text),
                        metadata={
                            "source": source,
                            "content_hash": content_hash,
                            # Lets search fetch the chunks before and after a match.
                            "chunk_index": index,
                            **metadata,
                        },
                    )
                )
        return chunks

    def _pieces(self, passage: _Passage) -> Iterator[tuple[str, dict[str, Any]]]:
        for start, end in self._pack(passage.text):
            text = self._with_heading(passage.text[start:end].strip(), passage.heading)
            yield text, passage.metadata(start, end)

    def _with_heading(self, text: str, heading: str | None) -> str:
        """Only the first chunk under a heading contains it, so add it to the others."""
        if heading is None or heading in text:
            return text
        # A token is at least one character, so this can never push out chunk text.
        heading = heading[: self._heading_room].strip()
        return f"{heading}\n\n{text}" if heading else text

    def _pack(self, text: str) -> Iterator[tuple[int, int]]:
        """Fill each chunk with sentences, then start the next one with the last few."""
        # Keeping every piece this small guarantees room for the overlap beside it.
        largest_piece = self._size - self._overlap
        current: list[_Span] = []
        for start, end in _cut(text, 0, len(text), _SENTENCE_BREAK):
            for piece in self._fit(text, start, end, largest_piece):
                if current and _total(current) + piece.tokens > self._size:
                    yield current[0].start, current[-1].end
                    current = self._tail(text, current)
                current.append(piece)
        if current:
            yield current[0].start, current[-1].end

    def _fit(self, text: str, start: int, end: int, limit: int) -> list[_Span]:
        """Break a span into pieces of at most `limit` tokens: by line, word, then half."""
        tokens = self._count(text[start:end])
        if tokens <= limit or end - start == 1:
            return [_Span(start, end, tokens)]
        parts: list[tuple[int, int]] = []
        for pattern in _FALLBACK_BREAKS:
            parts = _cut(text, start, end, pattern)
            if len(parts) > 1:
                break
        else:
            middle = (start + end) // 2
            parts = [(start, middle), (middle, end)]
        return [piece for s, e in parts for piece in self._fit(text, s, e, limit)]

    def _tail(self, text: str, spans: list[_Span]) -> list[_Span]:
        """The end of a chunk to repeat: whole sentences, or part of one if it is long."""
        if not self._overlap:
            return []
        last = spans[-1]
        if last.tokens > self._overlap:
            spans = self._fit(text, last.start, last.end, self._overlap)
        tail: list[_Span] = []
        for span in reversed(spans):
            if _total(tail) + span.tokens > self._overlap:
                break
            tail.insert(0, span)
        return tail


def _origin(document: Document) -> tuple[str, str]:
    return document.metadata["source"], document.metadata["content_hash"]


def _passages(documents: Iterable[Document]) -> list[_Passage]:
    """Join PDF pages, and attach a heading with no text of its own to what follows it."""
    passages: list[_Passage] = []
    lone_headings: list[str] = []
    for document in documents:
        text = document.page_content
        page, heading = document.metadata.get("page"), document.metadata.get("heading")
        if page is not None:
            if not passages:
                passages.append(_Passage(""))
            passages[-1].add_page(text, page)
        elif text == heading:
            lone_headings.append(text)
        else:
            passages.append(_Passage("\n\n".join([*lone_headings, text]), heading))
            lone_headings = []
    if lone_headings:
        passages.append(_Passage("\n\n".join(lone_headings), lone_headings[-1]))
    return passages


def _cut(text: str, start: int, end: int, pattern: re.Pattern[str]) -> list[tuple[int, int]]:
    """Non-empty ranges between the matches of `pattern`."""
    ranges: list[tuple[int, int]] = []
    for match in pattern.finditer(text, start, end):
        if match.start() > start:
            ranges.append((start, match.start()))
        start = match.end()
    if end > start:
        ranges.append((start, end))
    return ranges


def _total(spans: list[_Span]) -> int:
    return sum(span.tokens for span in spans)


def _chunk_id(source: str, content_hash: str, index: int, text: str) -> str:
    # The text is included so that new chunk settings never reuse an old id.
    return str(uuid.uuid5(_NAMESPACE, "\n".join([source, content_hash, str(index), text])))
