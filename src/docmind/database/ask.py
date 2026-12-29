"""Answers a question with one approved query. The model chooses it, and never sees the data."""

import re
import time
from collections.abc import Callable
from datetime import date
from html import escape
from importlib.resources import files
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, ValidationError

from docmind.config import Settings
from docmind.database.period import Period, has_time_words, parse_period
from docmind.database.queries import NO_QUERY, NO_QUERY_TOOL, QUERIES, Query
from docmind.database.shop import MAX_ROWS, Row, Shop, open_shop
from docmind.generation.model import ModelCaller, StructuredModel, ToolChoice, load_tool_models
from docmind.logging import get_logger, step
from docmind.safety.injection import clean_text

log = get_logger(__name__)


class DataAnswer(BaseModel):
    model_config = ConfigDict(frozen=True)

    found: bool
    text: str = ""
    rows: tuple[Row, ...] = ()
    # There are more rows than these.
    partial: bool = False
    # What ran, so that people can see how the question was understood.
    query: str | None = None
    values: dict[str, str | int] = {}
    # Why there is no answer, if the person can do something about it.
    problem: str | None = None


class _NotUsable(Exception):
    """The chosen query would not answer the question. The text is for the person."""


class DataService:
    def __init__(
        self,
        shop: Shop,
        model: StructuredModel,
        backup: StructuredModel | None = None,
        today: Callable[[], date] = date.today,
        pause: Callable[[float], None] = time.sleep,
    ) -> None:
        self._shop = shop
        self._caller = ModelCaller(ToolChoice, model, backup, pause)
        self._today = today

    def ask(self, question: str, client: str) -> DataAnswer:
        """`client` must be verified already. It limits every query and is never from the model."""
        question = clean_text(question)
        rules = files("docmind.prompts").joinpath("query.md").read_text(encoding="utf-8")
        asked = f"Question: {escape(question, quote=False)}"
        with step("model"):
            reply = self._caller.ask([SystemMessage(rules), HumanMessage(asked)])
        choice = reply.parsed
        try:
            answer = self._answer(question, client, choice)
        except _NotUsable as err:
            answer = DataAnswer(found=False, problem=str(err) or None)
        log.info(
            "data_question_answered",
            answered_by=reply.answered_by,
            chosen=choice.name if choice.name in QUERIES else None,
            found=answer.found,
            rows=len(answer.rows),
        )
        return answer

    def run(self, name: str, values: dict[str, Any], client: str) -> DataAnswer:
        """Run one query with these values. Does not look at any question."""
        query = QUERIES[name]
        return self._run(query, query.values.model_validate(values).model_dump(), client)

    def _answer(self, question: str, client: str, choice: ToolChoice) -> DataAnswer:
        if choice.name is None or choice.name == NO_QUERY or choice.name not in QUERIES:
            raise _NotUsable
        query = QUERIES[choice.name]
        try:
            values = query.values.model_validate(choice.values).model_dump()
        except ValidationError as err:
            raise _NotUsable from err
        _check_values(question, query, values, self._shop.names(client))
        return self._run(query, values, client)

    def _run(self, query: Query, values: dict[str, Any], client: str) -> DataAnswer:
        period = self._period(values.get("period"))
        if "customer" in values:
            values = {**values, "customer": self._customer(values["customer"], client)}
        with step("query"):
            rows = self._shop.read(
                query.sql,
                {
                    **values,
                    "first": period.first.isoformat() if period else None,
                    "last": period.last.isoformat() if period else None,
                    # Last, so that nothing can replace it.
                    "client": client,
                },
            )
        if not rows:
            raise _NotUsable("the database has nothing that matches")
        shown = {name: value for name, value in values.items() if value is not None}
        if period:
            shown["period"] = str(period)
        return DataAnswer(
            found=True,
            text=query.text(rows, f" {period}" if period else ""),
            rows=tuple(rows[:MAX_ROWS]),
            partial=len(rows) > MAX_ROWS,
            query=query.name,
            values=shown,
        )

    def _period(self, words: str | None) -> Period | None:
        if words is None:
            return None
        period = parse_period(words, self._today())
        if period is None:
            raise _NotUsable("say the time with a year, such as March 2026 or 2026")
        return period

    def _customer(self, name: str, client: str) -> str:
        """The full name, if exactly one customer has this one."""
        known = self._shop.names(client)["customer"]
        wanted = _plain(name)
        found = [full for full in known if _plain(full) == wanted] or [
            full for full in known if _has_words(_plain(full), wanted)
        ]
        if len(found) != 1:
            raise _NotUsable("name one customer, as it is in the database")
        return found[0]


def _check_values(
    question: str, query: Query, values: dict[str, Any], names: dict[str, set[str]]
) -> None:
    """Every value must be in the question, and the question may ask for nothing more.

    A query that ignores part of the question gives a real number that is the wrong answer.
    """
    rest = _plain(question)
    for name, value in values.items():
        # The number of rows is in no way a fact, and people write "top three" or "the best".
        if value is None or (name == "limit" and not _has_words(rest, str(value))):
            continue
        if not _has_words(rest, _plain(str(value))):
            raise _NotUsable
        rest = re.sub(_words(_plain(str(value))), " | ", rest, count=1)
    if has_time_words(rest):
        raise _NotUsable("ask about one time only, such as March 2026")
    if re.search(r"\d", rest):
        raise _NotUsable
    for kind, known in names.items():
        for full in known if kind not in query.shows else ():
            # People shorten the names of customers.
            parts = _plain(full).split() if kind == "customer" else []
            if any(_has_words(rest, part) for part in [_plain(full), *parts] if len(part) > 3):
                raise _NotUsable


def _plain(text: str) -> str:
    return " ".join(text.lower().replace("’", "'").split())


def _words(text: str) -> str:
    # Also the plural, such as "desk lamps".
    return rf"(?<!\w){re.escape(text)}s?(?!\w)"


def _has_words(text: str, wanted: str) -> bool:
    return bool(wanted) and re.search(_words(wanted), text) is not None


def load_data_service(settings: Settings, today: Callable[[], date] = date.today) -> DataService:
    tools = [*(query.tool() for query in QUERIES.values()), NO_QUERY_TOOL]
    model, backup = load_tool_models(settings, tools, settings.llm_timeout_s)
    return DataService(open_shop(settings), model, backup, today)
