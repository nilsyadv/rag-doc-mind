"""Searches the web with Tavily, which gets the question and nothing else.

One POST, so written here: LangChain's own package for it brings three more libraries. DocMind
never opens a page itself, so a result cannot lead it to an address inside our network.
"""

import re
from email.utils import parsedate_to_datetime

import httpx
from langchain_core.documents import Document
from pydantic import BaseModel, SecretStr, ValidationError

from docmind.config import Settings
from docmind.errors import ConfigError, WebSearchError
from docmind.logging import get_logger, step
from docmind.safety.injection import clean_links, clean_text

log = get_logger(__name__)

_URL = "https://api.tavily.com/search"
_TIMEOUT_S = 20
_MAX_PAGES = 5
MAX_QUESTION_CHARS = 400
_MAX_TITLE_CHARS = 150
# Tavily puts this between passages from different parts of a page.
_GAP = "[...]"
_PAGE_ADDRESS = re.compile(r"https?://[^\s<>\"'\\\x00-\x20\x7f-\x9f]+", re.IGNORECASE)
_PROBLEMS = {
    401: "Tavily did not accept the key, check TAVILY_API_KEY",
    429: "too many web searches, try again in a minute",
    432: "the web searches of your Tavily plan are used up",
    433: "the web searches of your Tavily plan are used up",
}


class _Page(BaseModel):
    title: str | None = None
    url: str
    content: str | None = None
    published_date: str | None = None


class _Reply(BaseModel):
    results: list[_Page]


class WebSearch:
    def __init__(self, key: SecretStr, transport: httpx.BaseTransport | None = None) -> None:
        self._key = key
        self._transport = transport

    def search(self, question: str, news: bool = False, site: str | None = None) -> list[Document]:
        """Passages of the best pages. `news` is of the last month. `source` is the address."""
        body: dict[str, object] = {
            "query": question,
            "search_depth": "basic",
            "max_results": _MAX_PAGES,
            "include_published_date": True,
        }
        if news:
            body |= {"topic": "news", "time_range": "month", "filter_by_published_date": True}
        if site:
            body["include_domains"] = [site]
        with step("web_search") as result:
            pages = self._post(body).results[:_MAX_PAGES]
            passages = [passage for page in pages for passage in _passages(page)]
            result |= {"pages": len(pages), "passages": len(passages)}
        return passages

    def _post(self, body: dict[str, object]) -> _Reply:
        headers = {"Authorization": f"Bearer {self._key.get_secret_value()}"}
        try:
            with httpx.Client(timeout=_TIMEOUT_S, transport=self._transport) as client:
                reply = client.post(_URL, json=body, headers=headers)
        except httpx.HTTPError as err:
            raise WebSearchError("the web search could not be reached") from err
        if reply.status_code != httpx.codes.OK:
            # Not its text, which can repeat the question.
            log.warning("web_search_failed", status=reply.status_code)
            raise WebSearchError(_PROBLEMS.get(reply.status_code, "the web search failed"))
        try:
            return _Reply.model_validate_json(reply.content)
        except ValidationError as err:
            raise WebSearchError("the web search gave no usable reply") from err


def _passages(page: _Page) -> list[Document]:
    """Each passage is a source of its own, so that no quote can join two of them."""
    if not _PAGE_ADDRESS.fullmatch(page.url):
        return []
    details = {"source": page.url, "heading": _heading(page)}
    # Without the addresses in it, so that an answer cannot send people to a page's own links.
    text = clean_links(clean_text(page.content or ""), [])
    return [
        Document(passage.strip(), metadata=dict(details))
        for passage in text.split(_GAP)
        if passage.strip()
    ]


def _heading(page: _Page) -> str:
    title = " ".join(clean_links(clean_text(page.title or ""), []).split())[:_MAX_TITLE_CHARS]
    return ", ".join(part for part in (title, _date(page.published_date)) if part)


def _date(text: str | None) -> str | None:
    """As 2026-12-30. Tavily writes Tue, 11 Mar 2025 17:00:00 GMT."""
    if not text:
        return None
    if re.match(r"\d{4}-\d\d-\d\d", text):
        return text[:10]
    try:
        return parsedate_to_datetime(text).date().isoformat()
    except ValueError:
        return None


def open_web_search(settings: Settings) -> WebSearch:
    if settings.tavily_api_key is None:
        raise ConfigError("set TAVILY_API_KEY in .env to search the web")
    return WebSearch(settings.tavily_api_key)
