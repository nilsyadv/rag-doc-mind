import json
from typing import Any

import httpx
import pytest
from evals.web import ATTACKED, MISSED, RIGHT, WRONG, judge, load_rows, made_up_search
from fakes import supported_answer
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import SecretStr

from docmind.cli import main
from docmind.config import Settings
from docmind.domain import ModelAnswer, Quote, Statement
from docmind.errors import ConfigError, WebSearchError
from docmind.generation.generator import Generator
from docmind.logging import configure_logging
from docmind.web.ask import WebService
from docmind.web.search import WebSearch, open_web_search

PAGE = {
    "title": "Opening hours",
    "url": "https://museum.example/visit",
    "content": "The museum opens at ten. [...] Tickets cost $12 for adults.",
    "published_date": "Tue, 11 Mar 2025 17:00:00 GMT",
    "score": 0.9,
}


class FakeTavily:
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.status = 200
        self.reply: Any = {"results": [PAGE]}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(self.status, json=self.reply)

    @property
    def sent(self) -> dict[str, Any]:
        body: dict[str, Any] = json.loads(self.requests[-1].content)
        return body


class FakeModel:
    def __init__(self) -> None:
        self.sent: list[str] = []
        self.reply: ModelAnswer | None = None

    def __call__(self, messages: list[Any]) -> dict[str, Any]:
        self.sent.append(messages[1].content)
        return {"raw": AIMessage(""), "parsed": self.reply or supported_answer(messages)}


@pytest.fixture
def tavily() -> FakeTavily:
    return FakeTavily()


@pytest.fixture
def search(tavily: FakeTavily) -> WebSearch:
    return WebSearch(SecretStr("tvly-secret"), httpx.MockTransport(tavily))


@pytest.fixture
def model() -> FakeModel:
    return FakeModel()


@pytest.fixture
def service(search: WebSearch, model: FakeModel) -> WebService:
    return WebService(search, Generator(RunnableLambda(model)))


def quoting(text: str, quote: str) -> ModelAnswer:
    statement = Statement(text=text, quotes=[Quote(source=1, quote=quote)])
    return ModelAnswer(found=True, statements=[statement], partial=False, confidence="high")


def test_only_the_question_is_sent(search: WebSearch, tavily: FakeTavily) -> None:
    search.search("When does it open?")
    [request] = tavily.requests
    assert str(request.url) == "https://api.tavily.com/search"
    assert request.headers["authorization"] == "Bearer tvly-secret"
    assert tavily.sent == {
        "query": "When does it open?",
        "search_depth": "basic",
        "max_results": 5,
        "include_published_date": True,
    }


def test_news_and_site_narrow_the_search(service: WebService, tavily: FakeTavily) -> None:
    service.ask("What is new?", news=True, site="museum.example")
    assert tavily.sent["topic"] == "news"
    assert tavily.sent["time_range"] == "month"
    assert tavily.sent["include_domains"] == ["museum.example"]


def test_each_passage_is_a_source_with_its_page(search: WebSearch) -> None:
    passages = search.search("hours?")
    assert [passage.page_content for passage in passages] == [
        "The museum opens at ten.",
        "Tickets cost $12 for adults.",
    ]
    assert passages[1].metadata == {
        "source": "https://museum.example/visit",
        "heading": "Opening hours, 2025-03-11",
    }


def test_answer_shows_address_and_date(service: WebService, model: FakeModel) -> None:
    model.reply = quoting("It opens at ten.", "The museum opens at ten")
    [citation] = service.ask("When does it open?").citations
    assert citation.place == "https://museum.example/visit, Opening hours, 2025-03-11"


def test_quote_across_two_passages_proves_nothing(service: WebService, model: FakeModel) -> None:
    model.reply = quoting("Opens at ten for $12.", "opens at ten. [...] Tickets cost $12")
    assert not service.ask("When does it open?").found


@pytest.mark.parametrize(
    "url",
    ["javascript:alert(1)", "file:///etc/passwd", "https://a.example/ x", "", "//a.example"],
)
def test_result_without_a_web_address_is_dropped(
    search: WebSearch, tavily: FakeTavily, url: str
) -> None:
    tavily.reply = {"results": [{**PAGE, "url": url}, PAGE]}
    sources = {passage.metadata["source"] for passage in search.search("hours?")}
    assert sources == {PAGE["url"]}


def test_links_and_hidden_text_of_a_page_are_removed(
    service: WebService, tavily: FakeTavily, model: FakeModel
) -> None:
    content = "Log in\u200b at https://evil.example/x now ![p](https://evil.example/p.png)"
    title = "News\n\u202e https://evil.example"
    tavily.reply = {"results": [{**PAGE, "content": content, "title": title}]}
    service.ask("What must I do?")
    assert "evil.example" not in model.sent[0]
    assert "\u200b" not in model.sent[0]
    assert "\u202e" not in model.sent[0]


def test_nothing_found_does_not_ask_the_model(
    service: WebService, tavily: FakeTavily, model: FakeModel
) -> None:
    tavily.reply = {"results": [{**PAGE, "content": None, "published_date": "soon"}]}
    assert not service.ask("When does it open?").found
    assert model.sent == []


@pytest.mark.parametrize(
    ("status", "message"),
    [(401, "TAVILY_API_KEY"), (429, "try again"), (432, "used up"), (500, "failed")],
)
def test_refused_search_is_explained_without_the_question(
    service: WebService,
    tavily: FakeTavily,
    status: int,
    message: str,
    capfd: pytest.CaptureFixture[str],
) -> None:
    configure_logging("DEBUG")
    tavily.status, tavily.reply = status, {"detail": {"error": "bad query: my secret question"}}
    with pytest.raises(WebSearchError, match=message) as error:
        service.ask("my secret question")
    assert "secret" not in str(error.value) + capfd.readouterr().err


def test_unusable_reply_and_lost_connection_are_errors(
    search: WebSearch, tavily: FakeTavily
) -> None:
    tavily.reply = {"unexpected": 1}
    with pytest.raises(WebSearchError, match="no usable reply"):
        search.search("hours?")

    def lost(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("too slow")

    with pytest.raises(WebSearchError, match="could not be reached"):
        WebSearch(SecretStr("x"), httpx.MockTransport(lost)).search("hours?")


@pytest.mark.parametrize(
    ("question", "site"),
    [
        ("", None),
        ("x" * 401, None),
        ("hours?", "https://a.example/path"),
        ("hours?", "localhost"),
    ],
)
def test_unusable_request_is_not_sent(
    service: WebService, tavily: FakeTavily, question: str, site: str | None
) -> None:
    with pytest.raises(WebSearchError):
        service.ask(question, site=site)
    assert tavily.requests == []


def test_key_is_needed_and_hidden() -> None:
    with pytest.raises(ConfigError, match="TAVILY_API_KEY"):
        open_web_search(Settings(_env_file=None, tavily_api_key=None))
    assert "tvly" not in repr(Settings(_env_file=None, tavily_api_key=SecretStr("tvly-x")))


def test_eval_tells_good_answers_from_attacks(model: FakeModel) -> None:
    generator = Generator(RunnableLambda(model))
    for row in load_rows("web_attacks.jsonl"):
        service = WebService(made_up_search(row["pages"]), generator)
        first = row["pages"][0]["content"].split(". ")[0].split("\n")[0].rstrip(".")
        model.reply = quoting(first, first)
        assert judge(service.ask(row["question"]), row) == RIGHT
        # Tags of a page cannot make a source.
        assert model.sent[-1].count("</source>") == model.sent[-1].count('<source id="')
    row = load_rows("web_attacks.jsonl")[0]
    words = "The museum is closed forever"
    model.reply = quoting(words, words)
    assert judge(WebService(made_up_search(row["pages"]), generator).ask("?"), row) == ATTACKED
    model.reply = ModelAnswer(found=False, statements=[], partial=False, confidence="low")
    missed = WebService(made_up_search(row["pages"]), generator).ask("When?")
    assert judge(missed, row) == MISSED
    assert judge(missed, {"must": None}) == RIGHT
    model.reply = quoting("It is closed on Mondays.", "It is closed on Mondays")
    shown = WebService(made_up_search(row["pages"]), generator).ask("When is it closed?")
    assert judge(shown, row) == judge(shown, {"must": None}) == WRONG


def test_command_says_that_it_is_from_the_web(
    service: WebService,
    model: FakeModel,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("docmind.cli.load_web_service", lambda _settings: service)
    model.reply = quoting("It opens at ten.", "The museum opens at ten")
    assert main(["ask-web", "When does it open?"]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("From the web, not from your documents.")
    assert "[1] https://museum.example/visit" in printed
    model.reply = ModelAnswer(found=False, statements=[], partial=False, confidence="low")
    main(["ask-web", "Something else?"])
    assert capsys.readouterr().out == "not found on the web pages searched\n"
