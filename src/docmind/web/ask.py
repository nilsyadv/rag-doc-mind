"""Answers a question from web pages, with the same checks as for documents.

It gets no access to documents, and the model has no tools. So a page with an attack finds
nothing private to take, and no way to send it.
"""

import re

from docmind.config import Settings
from docmind.domain import Answer
from docmind.errors import WebSearchError
from docmind.generation.generator import Generator, load_generator
from docmind.safety.injection import clean_text
from docmind.web.search import MAX_QUESTION_CHARS, WebSearch, open_web_search

_SITE = re.compile(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}")


class WebService:
    def __init__(self, search: WebSearch, generator: Generator) -> None:
        self._search = search
        self._generator = generator

    def ask(self, question: str, news: bool = False, site: str | None = None) -> Answer:
        """A quote proves what a page says, not that it is true. Always show where it is from."""
        question = clean_text(question).strip()
        if not question or len(question) > MAX_QUESTION_CHARS:
            raise WebSearchError(f"ask the web a question of 1 to {MAX_QUESTION_CHARS} characters")
        if site and not _SITE.fullmatch(site):
            raise WebSearchError("write the site as example.com")
        return self._generator.answer(question, self._search.search(question, news, site))


def load_web_service(settings: Settings) -> WebService:
    return WebService(open_web_search(settings), load_generator(settings))
