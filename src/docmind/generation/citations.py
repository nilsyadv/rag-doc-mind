"""Shows an answer only if the sources support it, and numbers its citations."""

import re
import unicodedata
from collections.abc import Sequence
from html import unescape

from langchain_core.documents import Document

from docmind.domain import NOT_FOUND, Answer, Citation, ModelAnswer, Statement
from docmind.logging import get_logger
from docmind.safety.injection import clean_links, clean_text
from docmind.utils import place_of

log = get_logger(__name__)

# The code adds these, so one written by the model is removed.
_MARKER = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")

# A shorter quote, such as "the staff", would prove nothing.
_MIN_QUOTE_WORDS = 3
# Chinese, Japanese and Thai do not put spaces between words, so there letters are counted.
_MIN_QUOTE_LETTERS = 6
_UNSPACED = re.compile("[\u0e00-\u0eff\u3040-\u30ff\u3400-\u9fff]")

_SAME_MARKS = str.maketrans(
    {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"}
    | {"\u2212": "-", "\u2011": "-", "\u2010": "-", "\u00ad": None}
)
_NUMBER = re.compile(r"\d+(?:\.\d+)*")
_THOUSANDS = re.compile(r"(?<=\d)[,'](?=\d{3}(?!\d))")


class _Unsupported(Exception):
    """The message is the reason for the log. It never holds text from the answer."""


def check_answer(reply: ModelAnswer, chunks: Sequence[Document]) -> Answer:
    """One unsupported statement makes the whole answer not found.

    Leaving it out could change the meaning of the rest, such as by losing an exception.
    """
    if not reply.found:
        return NOT_FOUND
    sources = [clean_text(chunk.page_content) for chunk in chunks]
    try:
        if not reply.statements:
            raise _Unsupported("no statement")
        text = " ".join(_check(statement, sources) for statement in reply.statements)
    except _Unsupported as reason:
        log.warning("answer_rejected", reason=str(reason), statements=len(reply.statements))
        return NOT_FOUND

    quotes: dict[int, list[str]] = {}
    for quote in (quote for statement in reply.statements for quote in statement.quotes):
        shown = clean_links(clean_text(quote.quote), sources).strip()
        if shown not in quotes.setdefault(quote.source, []):
            quotes[quote.source].append(shown)
    citations = tuple(
        Citation(
            number=number,
            source=chunks[number - 1].metadata["source"],
            place=place_of(chunks[number - 1].metadata),
            quotes=tuple(quotes[number]),
        )
        for number in sorted(quotes)
    )
    return Answer(
        found=True,
        text=text,
        partial=reply.partial,
        confidence=reply.confidence,
        citations=citations,
    )


def _check(statement: Statement, sources: Sequence[str]) -> str:
    """The statement with its source numbers added."""
    text = clean_links(_MARKER.sub("", clean_text(statement.text)), sources).strip()
    if not text:
        raise _Unsupported("empty statement")
    if not statement.quotes:
        raise _Unsupported("no quote")
    for quote in statement.quotes:
        if not 1 <= quote.source <= len(sources):
            raise _Unsupported("no such source")
        if not _is_quoted(quote.quote, sources[quote.source - 1]):
            raise _Unsupported("quote not in source")
    if not _numbers(text) <= _numbers(" | ".join(quote.quote for quote in statement.quotes)):
        raise _Unsupported("number not in quote")
    cited = sorted({quote.source for quote in statement.quotes})
    return f"{text} {''.join(f'[{number}]' for number in cited)}"


def _is_quoted(quote: str, source: str) -> bool:
    quote, source = _plain(quote).strip(" .,;:\"'"), _plain(source)
    long_enough = (
        len(re.findall(r"\w+", quote)) >= _MIN_QUOTE_WORDS
        or (len(quote) >= _MIN_QUOTE_LETTERS and _UNSPACED.search(quote))
        or quote == source.strip(" .,;:\"'")
    )
    if not quote or not long_enough:
        return False
    # Whole words and numbers only: "0 days" is not a quote from "30 days".
    before = r"(?<![a-z0-9])(?<![0-9][.,])" if re.match("[a-z0-9]", quote) else ""
    after = r"(?![a-z0-9])(?![.,][0-9])" if re.search("[a-z0-9]$", quote) else ""
    return re.search(before + re.escape(quote) + after, source) is not None


def _numbers(text: str) -> set[str]:
    found = _NUMBER.findall(_THOUSANDS.sub("", _plain(text)))
    # 05 in a date is the same as 5.
    return {number if "." in number else number.lstrip("0") or "0" for number in found}


def _plain(text: str) -> str:
    """Without differences that do not matter: capitals, spacing, quote marks, digit styles."""
    text = unicodedata.normalize("NFKC", unescape(clean_text(text))).translate(_SAME_MARKS)
    text = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)
    return " ".join(text.casefold().split())
