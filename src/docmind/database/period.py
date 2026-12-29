"""Turns words such as "March 2026" or "last month" into dates.

The model only copies the words from the question. It is not asked for dates, because small
models get them wrong, and nobody would notice.
"""

import re
from calendar import month_name, monthrange
from dataclasses import dataclass
from datetime import date, timedelta

_MONTHS = {name.lower(): number for number, name in enumerate(month_name) if name}
_MONTHS |= {name[:3]: number for name, number in _MONTHS.items()} | {"sept": 9}
_ANY_MONTH = "|".join(sorted(_MONTHS, key=len, reverse=True))
_YEAR = r"(?:19|20)\d\d"

# "may" and "march" are also verbs, so these need a word before or a number after them.
_CLEAR_MONTHS = "|".join(name for name in _MONTHS if name not in {"may", "march"})
_TIME_WORDS = re.compile(
    rf"\b(?:{_CLEAR_MONTHS}|(?:in|of|since|and|for|from|to|until|between) (?:may|march)"
    rf"|(?:may|march) \d+|{_YEAR}|q[1-4]|today|yesterday|tomorrow|tonight|days?|weeks?|weekly"
    r"|months?|monthly|quarters?|years?|yearly|annual|since|recent|recently|lately|ago)\b"
)


@dataclass(frozen=True)
class Period:
    """Both days are included."""

    first: date
    last: date

    def __str__(self) -> str:
        if self.first == self.last:
            return f"on {self.first}"
        return f"from {self.first} to {self.last}"


def has_time_words(text: str) -> bool:
    return bool(_TIME_WORDS.search(text.lower()))


def parse_period(words: str, today: date) -> Period | None:
    """None if it is not completely clear, such as a month without a year."""
    text = " ".join(re.sub(r"[,?.!]", " ", words.lower()).split())
    text = re.sub(r"^(?:in|during|on|for|of|the|all of)\s+(?:the\s+)?", "", text)
    if text.startswith("since "):
        start = _single(text.removeprefix("since "), today)
        return Period(start.first, today) if start and start.first <= today else None
    pair = re.fullmatch(r"between (.+) and (.+)|(?:from )?(.+) (?:to|until|through) (.+)", text)
    if not pair:
        return _single(text, today)
    start_text, end_text = (part for part in pair.groups() if part)
    end = _single(end_text, today)
    # In "January to March 2026" the year stands only at the end.
    year = re.search(rf"\b{_YEAR}$", end_text)
    start = _single(start_text, today) or (
        _single(f"{start_text} {year[0]}", today) if year else None
    )
    return Period(start.first, end.last) if start and end and start.first <= end.last else None


def _single(text: str, today: date) -> Period | None:
    if relative := _relative(text, today):
        return relative
    try:
        if found := re.fullmatch(rf"({_YEAR})", text):
            year = int(found[1])
            return Period(date(year, 1, 1), date(year, 12, 31))
        if found := re.fullmatch(rf"q([1-4])(?: of)? ({_YEAR})", text):
            return _months(int(found[2]), int(found[1]) * 3 - 2, 3)
        if found := re.fullmatch(rf"({_ANY_MONTH})(?: of)? ({_YEAR})", text):
            return _months(int(found[2]), _MONTHS[found[1]], 1)
        if found := re.fullmatch(rf"({_YEAR})-(\d\d)-(\d\d)", text):
            day = date(*(int(part) for part in found.groups()))
            return Period(day, day)
        if found := re.fullmatch(
            rf"(\d\d?)(?:st|nd|rd|th)?(?: of)? ({_ANY_MONTH}) ({_YEAR})", text
        ):
            day = date(int(found[3]), _MONTHS[found[2]], int(found[1]))
            return Period(day, day)
        if found := re.fullmatch(rf"({_ANY_MONTH}) (\d\d?)(?:st|nd|rd|th)? ({_YEAR})", text):
            day = date(int(found[3]), _MONTHS[found[1]], int(found[2]))
            return Period(day, day)
    except ValueError:  # such as 31 April
        return None
    return None


def _relative(text: str, today: date) -> Period | None:
    monday = today - timedelta(days=today.weekday())
    quarter = (today.month - 1) // 3 * 3 + 1
    match text:
        case "today":
            return Period(today, today)
        case "yesterday":
            return Period(today - timedelta(days=1), today - timedelta(days=1))
        case "this week":
            return Period(monday, monday + timedelta(days=6))
        case "last week":
            return Period(monday - timedelta(days=7), monday - timedelta(days=1))
        case "this month":
            return _months(today.year, today.month, 1)
        case "last month":
            return _months(today.year, today.month - 1, 1)
        case "this quarter":
            return _months(today.year, quarter, 3)
        case "last quarter":
            return _months(today.year, quarter - 3, 3)
        case "this year":
            return _months(today.year, 1, 12)
        case "last year":
            return _months(today.year - 1, 1, 12)
    return None


def _months(year: int, month: int, count: int) -> Period:
    """`month` may be 0 or less, which is in the year before."""
    start = year * 12 + month - 1
    end = start + count - 1
    last_year, last_month = end // 12, end % 12 + 1
    return Period(
        date(start // 12, start % 12 + 1, 1),
        date(last_year, last_month, monthrange(last_year, last_month)[1]),
    )
