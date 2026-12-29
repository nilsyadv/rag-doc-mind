"""Shows an answer only if the sources support it, and numbers its citations."""

import re
import unicodedata
from collections.abc import Sequence
from html import unescape

from langchain_core.documents import Document

from docmind.domain import (
    NOT_FOUND,
    Answer,
    CheckedStatement,
    Citation,
    ModelAnswer,
    Quote,
    Statement,
)
from docmind.logging import get_logger
from docmind.safety.injection import clean_links, clean_text
from docmind.utils import place_of

log = get_logger(__name__)

# The code says which sources prove a statement, so numbers written by the model are removed.
_MARKER = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")

# A shorter quote, such as "the staff", would prove nothing.
_MIN_QUOTE_WORDS = 3
# Chinese, Japanese and Thai do not put spaces between words, so there letters are counted.
_MIN_QUOTE_LETTERS = 6
_UNSPACED = re.compile("[\u0e00-\u0eff\u3040-\u30ff\u3400-\u9fff]")

_SAME_MARKS = str.maketrans(
    # Models often write 'none' for "none", because their answer is itself between double marks.
    {"\u2018": "'", "\u2019": "'", "\u201c": "'", "\u201d": "'", '"': "'"}
    | {"\u2013": "-", "\u2014": "-"}
    | {"\u2212": "-", "\u2011": "-", "\u2010": "-", "\u00ad": None}
)
# PDFs split words at the end of a line, as in "be-\ntween", and models write them whole.
# Not between digits, because 10-12 is not 1012. Not long dashes, which separate words.
_WORD_HYPHEN = re.compile("(?<=[^\\W\\d_])[-\u2010\u2011]\\s*(?=[^\\W\\d_])")
_ENDS = " .,;:\"'"
_NUMBER = re.compile(r"\d+(?:\.\d+)*")
_THOUSANDS = re.compile(r"(?<=\d)[,'](?=\d{3}(?!\d))")

# In PDF tables the sign often stands alone in its own column, or only in the first row.
_SIGN_SPACE = re.compile(r"(?<=[$€£¥])\s+(?=[\d(])")
_DOLLAR = re.compile(r"\$\s*(?=[\d(])")
_OTHER_MONEY = re.compile("[€£¥]")
# An answer with one of these may be the model's own calculation. English only.
_CALCULATED = re.compile(
    r"\b(?:average|mean|sum|total(?:s|ed)?|combined|ratio|growth|grew|rose|fell|more|less|higher"
    r"|lower|(?:differ|chang|increas|decreas|declin|drop|reduc)\w*)\b"
)
# Names in a question, such as those of a company. Words that also start questions are not names,
# nor are words that many companies share.
_NAME = re.compile(r"\b[A-Z]\w{2,}")
_NOT_NAME = re.compile(
    "are|can|company|corp|corporation|could|did|does|for|from|group|had|has|have|how|inc|limited"
    "|ltd|plc|should|the|was|were|what|when|where|which|who|whose|why|will|would"
)


class _Unsupported(Exception):
    """The message is the reason for the log. It never holds text from the answer."""


def check_answer(reply: ModelAnswer, chunks: Sequence[Document], question: str) -> Answer:
    """One unsupported statement makes the whole answer not found.

    Leaving it out could change the meaning of the rest, such as by losing an exception.
    """
    if not reply.found:
        return NOT_FOUND
    sources = [clean_text(chunk.page_content) for chunk in chunks]
    files = [chunk.metadata["source"] for chunk in chunks]
    try:
        if not reply.statements:
            raise _Unsupported("no statement")
        statements = [_with_right_sources(statement, sources) for statement in reply.statements]
        checked = tuple(_check(statement, sources, files, question) for statement in statements)
    except _Unsupported as reason:
        log.warning("answer_rejected", reason=str(reason), statements=len(reply.statements))
        return NOT_FOUND

    quotes: dict[int, list[str]] = {}
    for quote in (quote for statement in statements for quote in statement.quotes):
        shown = clean_links(clean_text(unescape(quote.quote)), sources).strip()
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
        statements=checked,
        partial=reply.partial,
        confidence=reply.confidence,
        citations=citations,
    )


def _with_right_sources(statement: Statement, sources: Sequence[str]) -> Statement:
    """Repairs two small mistakes in copying: the number of another source, and an added "$"."""
    quotes = [_with_right_source(quote, sources) for quote in statement.quotes]
    return statement.model_copy(update={"quotes": quotes})


def _with_right_source(quote: Quote, sources: Sequence[str]) -> Quote:
    if not 1 <= quote.source <= len(sources):
        return quote
    # The source that the model named comes first.
    order = sorted(range(1, len(sources) + 1), key=lambda number: number != quote.source)
    for text in (quote.quote, _DOLLAR.sub("", quote.quote)):
        for number in order:
            source = sources[number - 1]
            # "$5" must not pass for "€5".
            if text != quote.quote and _OTHER_MONEY.search(source):
                continue
            if _is_quoted(text, source):
                return Quote(source=number, quote=text)
    return quote


def _check(
    statement: Statement, sources: Sequence[str], files: Sequence[str], question: str
) -> CheckedStatement:
    # The sources are sent escaped, so models copy "&amp;" for "&".
    text = clean_text(unescape(statement.text))
    text = clean_links(_MARKER.sub("", text), sources).strip()
    if not text:
        raise _Unsupported("empty statement")
    if not statement.quotes:
        raise _Unsupported("no quote")
    for quote in statement.quotes:
        if not 1 <= quote.source <= len(sources):
            raise _Unsupported("no such source")
        if not _is_quoted(quote.quote, sources[quote.source - 1]):
            raise _Unsupported("quote not in source")
    cited = sorted({quote.source for quote in statement.quotes})
    quoted = " | ".join(quote.quote for quote in statement.quotes)
    if not _numbers(text) <= _numbers(quoted):
        if not _only_repeats_question(
            text, quoted, question, " | ".join(sources[number - 1] for number in cited)
        ):
            raise _Unsupported("number not in quote")
        if _other_file_fits_better(
            {files[number - 1] for number in cited}, files, sources, question
        ):
            raise _Unsupported("another document has the names in the question")
    return CheckedStatement(text=text, citations=tuple(cited))


def _only_repeats_question(text: str, quoted: str, question: str, cited: str) -> bool:
    """Whether the numbers that are not quoted only repeat the question, such as "in 2019".

    A row of a table rarely holds its year. The cited sources must still hold it, and the answer
    itself must be quoted.
    """
    said, asked = _numbers(text), _numbers(question)
    new_words = set(_CALCULATED.findall(_plain(text))) - set(_CALCULATED.findall(_plain(quoted)))
    return (
        not new_words
        and said - _numbers(quoted) <= asked & _numbers(cited)
        and bool((said - asked) & _numbers(quoted))
    )


def _other_file_fits_better(
    cited: set[str], files: Sequence[str], sources: Sequence[str], question: str
) -> bool:
    """A row such as "Net income 2,899" looks the same in every company's report."""
    words = {word.casefold() for word in _NAME.findall(question)}
    names = {word for word in words if not _NOT_NAME.fullmatch(word)}
    held: dict[str, set[str]] = {}
    for file, source in zip(files, sources, strict=True):
        held.setdefault(file, set()).update(names & set(re.findall(r"\w+", source.casefold())))
    return max(map(len, held.values())) > max(len(held[file]) for file in cited)


def _is_quoted(quote: str, source: str) -> bool:
    # Counted before the hyphens go, so "case-sensitive names" is three words.
    long_enough = len(re.findall(r"\w+", _plain(quote))) >= _MIN_QUOTE_WORDS
    quote = _plain(_WORD_HYPHEN.sub("", quote)).strip(_ENDS)
    if not quote:
        return False
    # The second is for a long dash that the model wrote as a hyphen.
    versions = (_plain(_WORD_HYPHEN.sub("", source)), _WORD_HYPHEN.sub("", _plain(source)))
    if not (
        long_enough
        or (len(quote) >= _MIN_QUOTE_LETTERS and _UNSPACED.search(quote))
        or quote == versions[0].strip(_ENDS)
    ):
        return False
    # Whole words and numbers only: "0 days" is not a quote from "30 days".
    before = r"(?<![a-z0-9])(?<![0-9][.,])" if re.match("[a-z0-9]", quote) else ""
    after = r"(?![a-z0-9])(?![.,][0-9])" if re.search("[a-z0-9]$", quote) else ""
    pattern = before + re.escape(quote) + after
    return any(re.search(pattern, version) for version in versions)


def _numbers(text: str) -> set[str]:
    found = _NUMBER.findall(_THOUSANDS.sub("", _plain(text)))
    # 05 in a date is the same as 5.
    return {number if "." in number else number.lstrip("0") or "0" for number in found}


def _plain(text: str) -> str:
    """Without differences that do not matter: capitals, spacing, quote marks, digit styles."""
    text = unicodedata.normalize("NFKC", unescape(clean_text(text))).translate(_SAME_MARKS)
    text = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)
    # The replacement character stands for what the PDF reader could not read.
    text = _SIGN_SPACE.sub("", text.replace("\ufffd", " "))
    return " ".join(text.casefold().split())
