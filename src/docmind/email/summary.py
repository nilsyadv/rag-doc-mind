"""Summarises emails one at a time, and shows only what a quote from the email proves."""

import time
from collections.abc import Callable
from html import escape
from importlib.resources import files

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict

from docmind.config import Settings
from docmind.domain import ModelAnswer
from docmind.email.mailbox import Email, Header, Mailbox, open_mailbox
from docmind.errors import AnswerTooLongError
from docmind.generation.citations import check_answer
from docmind.generation.model import ModelCaller, StructuredModel, load_models
from docmind.logging import get_logger, step
from docmind.safety.injection import clean_links, clean_text

log = get_logger(__name__)

MAX_EMAILS = 20
_MAX_CHARS = 6000


class Point(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    quotes: tuple[str, ...]


class EmailSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    email: Header
    # Empty if the model found nothing to tell, or if a point could not be proven.
    points: tuple[Point, ...]
    # The email was too long, so its end was not read.
    cut: bool


class EmailSummaries(BaseModel):
    model_config = ConfigDict(frozen=True)

    emails: tuple[EmailSummary, ...]
    # Older ones that were left out.
    left_out: int


class Summarizer:
    def __init__(
        self,
        mailbox: Mailbox,
        model: StructuredModel,
        backup: StructuredModel | None = None,
        pause: Callable[[float], None] = time.sleep,
    ) -> None:
        self._mailbox = mailbox
        self._caller = ModelCaller(ModelAnswer, model, backup, pause)

    def summarize(self, days: int) -> EmailSummaries:
        with step("mailbox"):
            emails, total = self._mailbox.recent(days, MAX_EMAILS)
        # One call for each, so that a bad email cannot change what is said about another.
        summaries = tuple(self.summarize_one(email) for email in emails)
        log.info(
            "emails_summarized",
            emails=len(emails),
            without_points=sum(not summary.points for summary in summaries),
        )
        return EmailSummaries(emails=summaries, left_out=total - len(emails))

    def summarize_one(self, email: Email) -> EmailSummary:
        sender, subject = _one_line(email.sender), _one_line(email.subject)
        body = clean_text(email.text)
        text = f"From: {sender}\nSubject: {subject}\nDate: {email.received_on}\n\n"
        text += body[:_MAX_CHARS]
        try:
            with step("model"):
                reply = self._caller.ask(_build_messages(text)).parsed
        except AnswerTooLongError:
            points: tuple[Point, ...] = ()
        else:
            points = _checked(reply, text)
        return EmailSummary(
            email=Header(
                id=email.id, sender=sender, subject=subject, received_on=email.received_on
            ),
            points=points,
            cut=len(body) > _MAX_CHARS,
        )


def _build_messages(text: str) -> list[BaseMessage]:
    rules = files("docmind.prompts").joinpath("summary.md").read_text(encoding="utf-8")
    # Escaped, so that an email cannot close its tag.
    return [SystemMessage(rules), HumanMessage(f"<email>\n{escape(text, quote=False)}\n</email>")]


def _checked(reply: ModelAnswer, text: str) -> tuple[Point, ...]:
    """One point without proof makes the whole summary empty, for the reason in citations.py."""
    source = [Document(text, metadata={"source": "email"})]
    points = []
    for statement in reply.statements:
        answer = check_answer(reply.model_copy(update={"statements": [statement]}), source, "")
        if not answer.found:
            return ()
        points.append(Point(text=answer.text, quotes=answer.citations[0].quotes))
    return tuple(points)


def _one_line(text: str) -> str:
    """The sender chose this text too. Without web addresses, because people see it at once."""
    return " ".join(clean_links(clean_text(text), []).split())


def load_summarizer(settings: Settings) -> Summarizer:
    return Summarizer(open_mailbox(), *load_models(settings, ModelAnswer, settings.llm_timeout_s))
