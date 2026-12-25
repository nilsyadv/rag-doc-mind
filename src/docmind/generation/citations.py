"""Checks the model's citations against the sources it was given."""

import re
from collections.abc import Sequence

from langchain_core.documents import Document

from docmind.domain import NOT_FOUND, Answer, Citation, ModelAnswer
from docmind.utils import place_of

# [1] or [1, 2]
_MARKER = re.compile(r"\s*\[(\d+(?:\s*,\s*\d+)*)\]")


def check_citations(reply: ModelAnswer, chunks: Sequence[Document]) -> Answer:
    """Drop citations of sources that were not sent. An answer left with none is not found."""
    if not reply.found:
        return NOT_FOUND

    cited = set(reply.citations)

    def keep_valid(marker: re.Match[str]) -> str:
        numbers = [int(number) for number in marker[1].split(",")]
        cited.update(numbers)
        valid = [f"[{number}]" for number in numbers if 1 <= number <= len(chunks)]
        return f" {''.join(valid)}" if valid else ""

    text = _MARKER.sub(keep_valid, reply.answer).strip()
    citations = tuple(
        Citation(number=number, source=chunk.metadata["source"], place=place_of(chunk.metadata))
        for number, chunk in enumerate(chunks, start=1)
        if number in cited
    )
    if not text or not citations:
        return NOT_FOUND
    return Answer(found=True, text=text, confidence=reply.confidence, citations=citations)
