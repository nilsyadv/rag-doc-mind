"""Turns the chunks and the question into the messages sent to the answer model."""

from collections.abc import Sequence
from html import escape
from importlib.resources import files

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from docmind.safety.injection import clean_text
from docmind.utils import place_of


def build_messages(question: str, chunks: Sequence[Document]) -> list[BaseMessage]:
    """Sources are numbered from 1, in the order given."""
    rules = files("docmind.prompts").joinpath("answer.md").read_text(encoding="utf-8")
    sources = "\n\n".join(_source(number, chunk) for number, chunk in enumerate(chunks, start=1))
    # Escaped too, because people paste text they did not write into a question.
    asked = escape(clean_text(question), quote=False)
    return [SystemMessage(rules), HumanMessage(f"{sources}\n\nQuestion: {asked}")]


def _source(number: int, chunk: Document) -> str:
    # Escaped, so text in a document cannot close its tag and pose as another source.
    place = escape(clean_text(place_of(chunk.metadata)))
    text = escape(clean_text(chunk.page_content), quote=False)
    return f'<source id="{number}" place="{place}">\n{text}\n</source>'
