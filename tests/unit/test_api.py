import json
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Barrier
from typing import Any

import jwt
import pytest
from fakes import FakeSparse, supported_answer
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.exceptions import ModelAPIError, ModelAuthenticationError
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from qdrant_client import QdrantClient

from docmind.accounts import Accounts
from docmind.api.app import create_app
from docmind.api.auth import TokenAuth
from docmind.api.deps import Services
from docmind.domain import Role
from docmind.errors import AccountExistsError, AnswerTooLongError, ConfigError, StorageError
from docmind.generation.generator import Generator
from docmind.index import ChunkStore
from docmind.ingestion.chunker import Chunker
from docmind.ingestion.pipeline import IngestPipeline
from docmind.logging import configure_logging
from docmind.query.rewrite import Rewriter, StandaloneQuestion
from docmind.rag import RagService
from docmind.retrieval.rerank import Reranker
from docmind.retrieval.retriever import Retriever

pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")

SECRET = "test-secret-" * 3

type Headers = dict[str, str]


class FakeLlm:
    """Cites the first source, and remembers what it was sent."""

    def __init__(self) -> None:
        self.sent: list[str] = []
        self.rewrites: list[str] = []
        self.error: Exception | None = None

    def __call__(self, messages: list[Any]) -> dict[str, Any]:
        if self.error:
            raise self.error
        self.sent.append(messages[1].content)
        parsed = supported_answer(messages)
        return {"raw": AIMessage(""), "parsed": parsed}

    def rewrite(self, messages: list[Any]) -> dict[str, Any]:
        if self.error:
            raise self.error
        self.rewrites.append(messages[1].content)
        return {"raw": AIMessage(""), "parsed": StandaloneQuestion(question="How long in Italy?")}


# Users are added when they first log in, so that tests need no setup of their own.
_accounts: Accounts


@pytest.fixture(autouse=True)
def accounts(tmp_path: Path) -> Accounts:
    global _accounts
    _accounts = Accounts(tmp_path / "accounts.db")
    return _accounts


@pytest.fixture
def llm() -> FakeLlm:
    return FakeLlm()


@pytest.fixture
def store() -> ChunkStore:
    dense = DeterministicFakeEmbedding(size=8)
    return ChunkStore(QdrantClient(":memory:"), "test", dense, FakeSparse())


@pytest.fixture
def api(store: ChunkStore, llm: FakeLlm) -> TestClient:
    reranker = Reranker(score=lambda _, texts: [1.0] * len(texts), min_relevance=0, limit=5)
    services = Services(
        auth=TokenAuth(SECRET, timedelta(hours=1), _accounts),
        accounts=_accounts,
        store=store,
        pipeline=IngestPipeline(Chunker(lambda t: len(t.split()), 50, 20, 0), store),
        rag=RagService(
            Retriever(store, reranker, 20),
            Rewriter(RunnableLambda(llm.rewrite), pause=lambda _: None),
            Generator(RunnableLambda(llm), pause=lambda _: None),
        ),
        max_upload_bytes=5000,
    )
    return TestClient(create_app(services), raise_server_exceptions=False)


def login(client: str = "acme", user: str = "asha", role: Role = Role.EDITOR) -> Headers:
    known = _accounts.find_login(client, user)
    if known is None:
        with suppress(AccountExistsError):
            _accounts.add_client(client)
        _accounts.add_user(client, user, role)
    elif known.role is not role:
        _accounts.change_user(client, user, role)
    token = TokenAuth(SECRET, timedelta(hours=1), _accounts).create(client, user)
    return {"Authorization": f"Bearer {token}"}


def upload(
    api: TestClient, name: str = "note.txt", content: bytes = b"Some text.", **form: Any
) -> Any:
    return api.post("/documents", headers=login(), files={"file": (name, content)}, data=form)


def sources(api: TestClient, headers: Headers, **body: Any) -> list[str]:
    response = api.post("/ask", headers=headers, json={"question": "why?", **body})
    assert response.status_code == 200
    return [citation["source"] for citation in response.json()["citations"]]


def test_uploaded_file_answers_questions(api: TestClient) -> None:
    assert upload(api).json() == {"source": "note.txt", "status": "saved"}
    assert upload(api).json() == {"source": "note.txt", "status": "unchanged"}
    response = api.post("/ask", headers=login(role=Role.READER), json={"question": "why?"})
    assert response.json() == {
        "found": True,
        "question": None,
        "statements": [{"text": "Yes.", "citations": [1]}],
        "partial": False,
        "confidence": "high",
        "citations": [
            {"number": 1, "source": "note.txt", "place": "note.txt", "quotes": ["Some text."]}
        ],
    }


def test_pasted_text_can_be_saved_and_deleted(api: TestClient) -> None:
    body = {"name": "2025/my note", "text": "Some text."}
    assert api.post("/documents/text", headers=login(), json=body).json()["status"] == "saved"
    assert sources(api, login()) == ["2025/my note"]
    assert api.delete("/documents/2025/my note", headers=login()).status_code == 204
    assert sources(api, login()) == []


def test_clients_cannot_reach_each_other(api: TestClient, llm: FakeLlm) -> None:
    upload(api)
    outsider = login(client="globex")
    assert sources(api, outsider) == []
    assert sources(api, outsider, client="acme", user="asha") == []
    assert llm.sent == []
    api.delete("/documents/note.txt", headers=outsider)
    assert sources(api, login()) == ["note.txt"]


def test_private_document_is_only_for_its_users(api: TestClient) -> None:
    upload(api, users=["ravi", "mei"], doc_type="policy", tags=["hr"])
    assert sources(api, login(user="asha")) == []
    assert sources(api, login(user="mei")) == ["note.txt"]
    assert sources(api, login(user="mei"), doc_type="policy", tags=["hr", "tax"]) == ["note.txt"]
    assert sources(api, login(user="mei"), doc_type="invoice") == []


CALLS: list[Callable[[TestClient, Headers], Any]] = [
    lambda api, headers: api.post("/documents", headers=headers, files={"file": ("a.txt", b"x")}),
    lambda api, headers: api.post(
        "/documents/text", headers=headers, json={"name": "a", "text": "x"}
    ),
    lambda api, headers: api.delete("/documents/a.txt", headers=headers),
    lambda api, headers: api.post("/ask", headers=headers, json={"question": "why?"}),
    lambda api, headers: api.delete("/documents?confirm=acme", headers=headers),
    lambda api, headers: api.delete("/admin/documents?confirm=all clients", headers=headers),
    lambda api, headers: api.get("/documents", headers=headers),
]
CALL_NAMES = ["upload", "text", "delete", "ask", "clear", "clear every client", "list"]


@pytest.mark.parametrize("call", CALLS[:3] + CALLS[4:6], ids=CALL_NAMES[:3] + CALL_NAMES[4:6])
def test_readers_cannot_change_documents(
    api: TestClient, call: Callable[[TestClient, Headers], Any]
) -> None:
    assert call(api, login(role=Role.READER)).status_code == 403


@pytest.mark.parametrize("call", CALLS[:3] + CALLS[4:5], ids=CALL_NAMES[:3] + CALL_NAMES[4:5])
def test_admins_cannot_change_a_clients_documents(
    api: TestClient, call: Callable[[TestClient, Headers], Any]
) -> None:
    assert call(api, login(role=Role.ADMIN)).status_code == 403


def test_clearing_a_client_leaves_the_others(api: TestClient) -> None:
    globex = login(client="globex")
    upload(api)
    upload(api, name="private.txt", users=["mei"])
    api.post("/documents/text", headers=globex, json={"name": "other", "text": "Some text."})

    response = api.delete("/documents", headers=login(), params={"confirm": "acme"})
    assert response.json() == {"deleted_passages": 2}
    assert sources(api, login()) == sources(api, login(user="mei")) == []
    assert sources(api, globex) == ["other"]

    # The same file again, so nothing may still count as stored.
    assert upload(api).json()["status"] == "saved"
    assert sources(api, login()) == ["note.txt"]


def test_admin_clears_every_client(api: TestClient) -> None:
    globex = login(client="globex")
    upload(api)
    api.post("/documents/text", headers=globex, json={"name": "other", "text": "Some text."})

    # Editors may not, even with the right words.
    path, confirm = "/admin/documents", {"confirm": "all clients"}
    assert api.delete(path, headers=login(), params=confirm).status_code == 403
    assert sources(api, login()) == ["note.txt"]

    response = api.delete(path, headers=login(role=Role.ADMIN), params=confirm)
    assert response.json() == {"deleted_passages": 2}
    assert sources(api, login()) == sources(api, globex) == []
    assert upload(api).json()["status"] == "saved"
    assert sources(api, login()) == ["note.txt"]


@pytest.mark.parametrize("confirm", [None, "", "yes", "globex", "ACME"])
def test_nothing_is_cleared_without_the_right_words(api: TestClient, confirm: str | None) -> None:
    upload(api)
    params = {} if confirm is None else {"confirm": confirm}
    for path, role in (("/documents", Role.EDITOR), ("/admin/documents", Role.ADMIN)):
        assert api.delete(path, headers=login(role=role), params=params).status_code == 422
    assert sources(api, login()) == ["note.txt"]


def signed(secret: str = SECRET, algorithm: str = "HS256", **changes: Any) -> str:
    expires = datetime.now(UTC) + timedelta(hours=1)
    claims = {"client": "acme", "sub": "asha", "version": 1, "exp": expires, **changes}
    present = {name: value for name, value in claims.items() if value is not None}
    return jwt.encode(present, secret, algorithm=algorithm)


BAD_TOKENS = {
    "garbage": "abc",
    "other secret": signed("other-secret-" * 3),
    "unsigned": signed("", "none"),
    "expired": signed(exp=datetime.now(UTC) - timedelta(seconds=1)),
    "never expires": signed(exp=None),
    "no user": signed(sub=None),
    "blank user": signed(sub=" "),
    "no client": signed(client=None),
    "no version": signed(version=None),
    "other version": signed(version=2),
    "unknown user": signed(sub="nobody"),
    "user of another client": signed(client="globex"),
}


@pytest.mark.parametrize("token", BAD_TOKENS.values(), ids=BAD_TOKENS.keys())
def test_bad_token_is_refused(api: TestClient, token: str) -> None:
    assert api.post("/ask", json={"question": "why?"}, headers=login()).status_code == 200
    response = CALLS[3](api, {"Authorization": f"Bearer {token}"})
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize("call", CALLS, ids=CALL_NAMES)
def test_every_endpoint_needs_a_token(
    api: TestClient, call: Callable[[TestClient, Headers], Any]
) -> None:
    assert call(api, {}).status_code == 401


def test_short_secret_is_refused(accounts: Accounts) -> None:
    with pytest.raises(ConfigError, match="32"):
        TokenAuth("short", timedelta(hours=1), accounts)


@pytest.mark.parametrize("question", ["", "  ", "x" * 2001])
def test_question_length_is_limited(api: TestClient, question: str) -> None:
    response = api.post("/ask", headers=login(), json={"question": question})
    assert response.status_code == 422


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("a.exe", b"x"),
        ("a.pdf", b"not a pdf"),
        ("a.txt", b"  "),
        (".txt", b"x"),
        ("a\u202etxt.txt", b"x"),
    ],
)
def test_unusable_file_is_refused(api: TestClient, name: str, content: bytes) -> None:
    response = upload(api, name, content)
    assert response.status_code == 422
    assert "/" not in json.dumps(response.json()).replace("a.pdf", "")


@pytest.mark.parametrize("name", ["../../etc/note.txt", "C:\\docs\\note.txt", "/note.txt"])
def test_folders_in_a_file_name_are_dropped(api: TestClient, name: str) -> None:
    assert upload(api, name).json()["source"] == "note.txt"


def test_too_large_request_is_refused(api: TestClient) -> None:
    assert upload(api, content=b"x" * 6000).status_code == 413

    def pieces() -> Any:  # sent without saying how large it is
        for _ in range(60):
            yield b"x" * 100

    assert api.post("/documents/text", headers=login(), content=pieces()).status_code == 413


def test_failures_do_not_reveal_details(
    api: TestClient, llm: FakeLlm, store: ChunkStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    upload(api)
    llm.error = ModelAuthenticationError("secret key")
    response = CALLS[3](api, login())
    assert response.status_code == 502
    assert "secret" not in response.text
    assert "key" not in response.text

    def fail(*_: object, **__: object) -> None:
        raise StorageError("secret address")

    monkeypatch.setattr(store, "search", fail)
    response = CALLS[3](api, login())
    assert response.status_code == 503
    assert "secret" not in response.text


HISTORY = [{"question": "How long in Spain?", "answer": "10 days. [1]"}]


def ask_follow_up(api: TestClient, headers: Headers) -> Any:
    body = {"question": "And in Italy?", "history": HISTORY}
    return api.post("/ask", headers=headers, json=body)


def test_follow_up_is_searched_and_answered_as_a_full_question(
    api: TestClient, llm: FakeLlm
) -> None:
    upload(api)
    assert ask_follow_up(api, login()).json()["question"] == "How long in Italy?"
    assert "How long in Spain?" in llm.rewrites[0]
    assert "Question: How long in Italy?" in llm.sent[0]
    assert "Spain" not in llm.sent[0]  # the earlier chat is never a source


def test_history_gives_no_access(api: TestClient, llm: FakeLlm) -> None:
    upload(api, users=["mei"])
    reply = ask_follow_up(api, login(user="asha")).json()
    assert (reply["found"], reply["question"]) == (False, "How long in Italy?")
    assert llm.sent == []


def test_first_question_is_not_rewritten(api: TestClient, llm: FakeLlm) -> None:
    upload(api)
    sources(api, login())
    assert llm.rewrites == []


def test_busy_model_while_rewriting_asks_the_caller_to_wait(api: TestClient, llm: FakeLlm) -> None:
    llm.error = ModelAPIError("secret details")
    assert ask_follow_up(api, login()).status_code == 503


def test_busy_model_asks_the_caller_to_wait(api: TestClient, llm: FakeLlm) -> None:
    upload(api)
    llm.error = ModelAPIError("secret details")
    response = CALLS[3](api, login())
    assert response.status_code == 503
    assert response.headers["retry-after"] == "60"
    assert response.json() == {
        "detail": "the answer model is busy, try again in a minute",
        "track_id": response.headers["x-track-id"],
    }


def test_too_long_answer_asks_for_a_narrower_question(api: TestClient, llm: FakeLlm) -> None:
    upload(api)
    llm.error = AnswerTooLongError("the answer was too long, ask a narrower question")
    response = CALLS[3](api, login())
    assert response.status_code == 422
    assert "narrower question" in response.json()["detail"]


def test_health_needs_no_token(
    api: TestClient, store: ChunkStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert api.get("/health").status_code == 200
    monkeypatch.setattr(store, "is_up", lambda: False)
    assert api.get("/health").status_code == 503


def test_log_has_the_result_but_no_content(
    api: TestClient, capfd: pytest.CaptureFixture[str]
) -> None:
    headers = login()
    configure_logging("DEBUG")
    upload(api, "salary.txt", b"Private words.")
    response = api.post("/ask", headers=headers, json={"question": "How much?"})
    api.delete("/documents/salary.txt", headers=headers)
    printed = capfd.readouterr().err
    lines = [json.loads(line) for line in printed.splitlines() if line.startswith("{")]
    requests = [line for line in lines if line["event"] == "request"]
    assert [(r["method"], r["route"], r["status"]) for r in requests] == [
        ("POST", "/documents", 200),
        ("POST", "/ask", 200),
        ("DELETE", "/documents/{source:path}", 204),
    ]
    assert requests[1]["track_id"] == response.headers["x-track-id"]
    # The question ran in another thread, and its steps still reach the request's line.
    assert set(requests[1]["steps_ms"]) == {"search", "rerank", "model", "check"}
    assert set(requests[0]["steps_ms"]) == {"load", "chunk", "save"}
    asked = [line["event"] for line in lines if line.get("track_id") == requests[1]["track_id"]]
    assert asked[0] == "request_started"
    assert {"search_done", "rerank_done", "model_done", "question_answered"} <= set(asked)
    assert all("track_id" in line for line in lines)
    for private in ("Private words", "How much", headers["Authorization"][7:]):
        assert private not in printed


@pytest.mark.parametrize(
    ("sent", "kept"),
    [("order-42.a_b", True), ("", False), ("x" * 65, False), ("two words", False), ("a;b", False)],
)
def test_caller_can_choose_a_safe_track_id(api: TestClient, sent: str, kept: bool) -> None:
    returned = api.get("/health", headers={"X-Track-Id": sent}).headers["x-track-id"]
    assert (returned == sent) is kept
    assert returned


def test_every_error_has_the_track_id(
    api: TestClient, llm: FakeLlm, store: ChunkStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    upload(api)

    def crash(*_: object) -> None:
        raise RuntimeError("secret details")

    responses = [
        api.post("/ask", json={"question": "why?"}),
        api.post("/ask", headers=login(), json={"question": ""}),
        api.post("/documents", headers=login(), files={"file": ("a.txt", b"x" * 9000)}),
        api.get("/nothing"),
    ]
    monkeypatch.setattr(store, "delete", crash)
    responses.append(api.delete("/documents/note.txt", headers=login()))
    assert [response.status_code for response in responses] == [401, 422, 413, 404, 500]
    for response in responses:
        assert response.json()["track_id"] == response.headers["x-track-id"]
        assert response.json()["detail"]
    assert "secret" not in responses[-1].text


def test_two_requests_at_once_keep_their_own_track_id(
    api: TestClient, store: ChunkStore, capfd: pytest.CaptureFixture[str], monkeypatch: Any
) -> None:
    configure_logging("DEBUG")
    upload(api)
    headers = login()
    together, search = Barrier(2, timeout=10), store.search

    def meet(*args: Any) -> Any:
        together.wait()  # both requests are now inside the search step
        return search(*args)

    monkeypatch.setattr(store, "search", meet)
    capfd.readouterr()

    def ask(track_id: str) -> int:
        sent = {**headers, "X-Track-Id": track_id}
        return api.post("/ask", headers=sent, json={"question": f"why {track_id}?"}).status_code

    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(ask, ["one", "two"])) == [200, 200]
    lines = [json.loads(x) for x in capfd.readouterr().err.splitlines() if x.startswith("{")]
    events = {
        name: sorted(line["event"] for line in lines if line.get("track_id") == name)
        for name in ("one", "two")
    }
    assert events["one"] == events["two"]
    assert len(events["one"]) + len(events["two"]) == len(lines)


def listed(api: TestClient, headers: Headers, **params: Any) -> list[str]:
    response = api.get("/documents", headers=headers, params=params)
    assert response.status_code == 200
    return [document["source"] for document in response.json()["documents"]]


def test_list_shows_the_details_but_no_text(api: TestClient) -> None:
    upload(api, users=["mei"], doc_type="policy", tags=["hr"])
    reply = api.get("/documents", headers=login())
    [document] = reply.json()["documents"]
    assert datetime.fromisoformat(document.pop("uploaded_at")).tzinfo
    assert document == {
        "source": "note.txt",
        "doc_type": "policy",
        "tags": ["hr"],
        "passages": 1,
        "users": ["mei"],
    }
    assert reply.json()["next"] is None
    assert "Some text" not in reply.text


def test_list_follows_the_role(api: TestClient) -> None:
    upload(api, name="open.txt")
    upload(api, name="private.txt", users=["mei"])
    reader = api.get("/documents", headers=login(role=Role.READER)).json()["documents"]
    assert [document["source"] for document in reader] == ["open.txt"]
    # That others may read less or more is not a reader's business.
    assert "users" not in reader[0]
    assert listed(api, login(user="mei", role=Role.READER)) == ["open.txt", "private.txt"]
    for role in (Role.EDITOR, Role.ADMIN):
        assert listed(api, login(role=role)) == ["open.txt", "private.txt"]
        assert listed(api, login(client="globex", role=role)) == []
    assert api.get("/documents", headers=login()).json()["documents"][0]["users"] is None


def test_list_can_be_narrowed(api: TestClient) -> None:
    upload(api, name="a.txt", doc_type="policy", tags=["hr"])
    upload(api, name="b.txt", doc_type="policy", tags=["tax"])
    upload(api, name="c.txt")
    assert listed(api, login(), doc_type="policy") == ["a.txt", "b.txt"]
    assert listed(api, login(), tags=["hr", "other"]) == ["a.txt"]
    assert listed(api, login(), doc_type="invoice") == []


def test_long_list_comes_in_pages(api: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("docmind.api.routes.documents._PAGE_SIZE", 2)
    names = [f"{number}.txt" for number in range(5)]
    for name in names:
        upload(api, name=name)
    upload(api, name="private.txt", users=["mei"])
    headers, seen, after, pages = login(role=Role.READER), [], None, 0
    while after or not pages:
        reply = api.get("/documents", headers=headers, params={"after": after} if after else {})
        seen += [document["source"] for document in reply.json()["documents"]]
        after, pages = reply.json()["next"], pages + 1
    assert (sorted(seen), pages) == (names, 3)
    assert api.get("/documents?after=nonsense", headers=headers).status_code == 422


def test_page_of_another_client_gives_nothing(
    api: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("docmind.api.routes.documents._PAGE_SIZE", 1)
    for name in ("a.txt", "b.txt"):
        upload(api, name=name)
    after = api.get("/documents", headers=login()).json()["next"]
    assert after
    assert listed(api, login(client="globex"), after=after) == []


ACCOUNT_CALLS = [
    ("GET", "/admin/clients", None),
    ("POST", "/admin/clients", {"name": "new"}),
    ("PATCH", "/admin/clients/acme", {"active": False}),
    ("GET", "/admin/clients/acme/users", None),
    ("POST", "/admin/clients/acme/users", {"name": "new", "role": "admin"}),
    ("PATCH", "/admin/clients/acme/users/asha", {"role": "admin"}),
    ("POST", "/admin/clients/acme/users/asha/tokens", None),
    ("DELETE", "/admin/clients/acme/users/asha/tokens", None),
    ("GET", "/admin/clients/acme/limits", None),
    ("GET", "/admin/record", None),
    ("PATCH", "/admin/clients/acme/limits", {"documents": 5}),
]


@pytest.mark.parametrize(("method", "path", "body"), ACCOUNT_CALLS)
def test_only_admins_manage_accounts(
    api: TestClient, accounts: Accounts, method: str, path: str, body: Any
) -> None:
    for role in (Role.READER, Role.EDITOR):
        headers = login(role=role)
        before = (accounts.clients(), accounts.users("acme"))
        assert api.request(method, path, headers=headers, json=body).status_code == 403
        assert (accounts.clients(), accounts.users("acme")) == before
    assert api.request(method, path, json=body).status_code == 401


def test_admin_adds_a_client_whose_user_can_log_in(api: TestClient) -> None:
    admin = login(client="ops", user="root", role=Role.ADMIN)
    new_user = {"name": "mei", "role": "editor"}
    assert api.post("/admin/clients", headers=admin, json={"name": "globex"}).status_code == 204
    users = "/admin/clients/globex/users"
    assert api.post(users, headers=admin, json=new_user).status_code == 204
    token = api.post(f"{users}/mei/tokens", headers=admin).json()["token"]
    mei = {"Authorization": f"Bearer {token}"}
    body = {"name": "note", "text": "Some text."}
    assert api.post("/documents/text", headers=mei, json=body).status_code == 200
    assert listed(api, mei) == ["note"]
    [shown] = api.get(users, headers=admin).json()
    assert (shown["name"], shown["role"], shown["active"]) == ("mei", "editor", True)
    # Nothing that helps to make a token is shown.
    assert set(shown) == {"name", "role", "active", "created_at"}


def test_changes_work_at_once_for_a_token_already_given(api: TestClient) -> None:
    upload(api)
    asha, other = login(), login(client="globex")
    admin = login(client="ops", user="root", role=Role.ADMIN)
    user = "/admin/clients/acme/users/asha"

    def change(path: str, **body: Any) -> None:
        assert api.patch(path, headers=admin, json=body).status_code == 204

    def status_of(headers: Headers) -> tuple[int, int]:
        asked = api.get("/documents", headers=headers)
        return asked.status_code, api.delete("/documents/none", headers=headers).status_code

    assert status_of(asha) == (200, 204)
    change(user, role="reader")
    assert status_of(asha) == (200, 403)
    change(user, role="editor")
    change("/admin/clients/acme", active=False)
    assert status_of(asha) == (401, 401)
    assert api.post(f"{user}/tokens", headers=admin).status_code == 404
    assert status_of(other) == (200, 204)
    change("/admin/clients/acme", active=True)
    assert status_of(asha) == (200, 204)
    assert listed(api, asha) == ["note.txt"]


def test_cancelled_tokens_stay_cancelled(api: TestClient) -> None:
    old, ravi = login(), login(user="ravi")
    admin = login(client="ops", user="root", role=Role.ADMIN)
    user = "/admin/clients/acme/users/asha"
    assert api.delete(f"{user}/tokens", headers=admin).status_code == 204
    assert api.get("/documents", headers=old).status_code == 401
    assert api.get("/documents", headers=ravi).status_code == 200
    new = {"Authorization": f"Bearer {api.post(f'{user}/tokens', headers=admin).json()['token']}"}
    assert api.get("/documents", headers=new).status_code == 200

    # Turning a user off and on again does not bring their tokens back.
    for active in (False, True):
        api.patch(user, headers=admin, json={"active": active})
        assert api.get("/documents", headers=new).status_code == 401


def test_account_mistakes_are_explained(api: TestClient) -> None:
    admin = login(role=Role.ADMIN)
    root = "/admin/clients"
    assert api.post(root, headers=admin, json={"name": "acme"}).status_code == 409
    asha = {"name": "asha", "role": "reader"}
    assert api.post(f"{root}/acme/users", headers=admin, json=asha).status_code == 409
    assert api.post(f"{root}/none/users", headers=admin, json=asha).status_code == 404
    assert api.get(f"{root}/none/users", headers=admin).status_code == 404
    assert api.patch(f"{root}/none", headers=admin, json={"active": True}).status_code == 404
    unknown = f"{root}/acme/users/none"
    assert api.patch(unknown, headers=admin, json={"role": "admin"}).status_code == 404
    assert api.post(f"{unknown}/tokens", headers=admin).status_code == 404
    assert api.delete(f"{unknown}/tokens", headers=admin).status_code == 404
    # "*" means everyone in the document store, and "/" would break the address.
    for name in ("*", "a/b", "", " ", "x" * 101):
        body = {"name": name, "role": "reader"}
        assert api.post(f"{root}/acme/users", headers=admin, json=body).status_code == 422
        assert api.post(root, headers=admin, json={"name": name}).status_code == 422


def test_question_limit_stops_before_the_model(
    api: TestClient, accounts: Accounts, llm: FakeLlm
) -> None:
    upload(api)
    assert sources(api, login(client="globex")) == []
    accounts.change_limits("acme", {"questions_per_minute": 2})
    assert sources(api, login()) == sources(api, login(user="ravi")) == ["note.txt"]
    sent = len(llm.sent)
    refused = api.post("/ask", headers=login(), json={"question": "something new?"})
    assert refused.status_code == 429
    assert 1 <= int(refused.headers["retry-after"]) <= 60
    assert "2 questions per minute" in refused.json()["detail"]
    assert len(llm.sent) == sent
    # Everything else, and every other client, goes on.
    assert listed(api, login()) == ["note.txt"]
    assert sources(api, login(client="globex")) == []


def test_unusable_question_is_not_counted(api: TestClient, accounts: Accounts) -> None:
    api.post("/ask", headers=login(), json={"question": ""})
    assert accounts.questions_asked("acme") == (0, 0)


def test_full_client_can_only_replace_documents(api: TestClient, accounts: Accounts) -> None:
    upload(api, name="a.txt")
    upload(api, name="b.txt", content=b"many words " * 200)
    accounts.change_limits("acme", {"documents": 2})
    refused = upload(api, name="c.txt")
    assert refused.status_code == 409
    assert "delete one first" in refused.json()["detail"]
    text = {"name": "c", "text": "Some text."}
    assert api.post("/documents/text", headers=login(), json=text).status_code == 409
    assert upload(api, name="a.txt", content=b"New text.").json()["status"] == "saved"
    globex = login(client="globex")
    assert api.post("/documents/text", headers=globex, json=text).status_code == 200
    api.delete("/documents/b.txt", headers=login())
    assert upload(api, name="c.txt").status_code == 200


def test_admin_sees_and_changes_limits(api: TestClient) -> None:
    upload(api)
    sources(api, login())
    admin = login(client="ops", user="root", role=Role.ADMIN)
    path = "/admin/clients/acme/limits"
    assert api.get(path, headers=admin).json() == {
        "questions_per_minute": {"limit": 10, "used": 1},
        "questions_per_day": {"limit": 200, "used": 1},
        "documents": {"limit": 100, "used": 1},
    }

    def limits_after(change: dict[str, Any]) -> list[int]:
        assert api.patch(path, headers=admin, json=change).status_code == 204
        return [row["limit"] for row in api.get(path, headers=admin).json().values()]

    assert limits_after({"questions_per_day": 5, "documents": 3}) == [10, 5, 3]
    assert limits_after({"questions_per_day": None}) == [10, 200, 3]
    for bad in (0, -1, "many", 10**9):
        assert api.patch(path, headers=admin, json={"documents": bad}).status_code == 422
    for method in ("GET", "PATCH"):
        unknown = api.request(method, "/admin/clients/none/limits", headers=admin, json={})
        assert unknown.status_code == 404


def recorded(api: TestClient, **params: Any) -> list[dict[str, Any]]:
    admin = login(client="ops", user="root", role=Role.ADMIN)
    response = api.get("/admin/record", headers=admin, params=params)
    assert response.status_code == 200
    actions: list[dict[str, Any]] = response.json()["actions"]
    return actions


def test_every_request_that_can_change_something_is_recorded(
    api: TestClient, accounts: Accounts
) -> None:
    paths = api.get("/openapi.json").json()["paths"]
    changing = [
        (method, path, about["summary"].lower())
        for path, methods in paths.items()
        for method, about in methods.items()
        if method != "get"
    ]
    assert len(changing) >= 12
    for method, path, name in changing:
        response = api.request(method.upper(), re.sub(r"{\w+}", "x", path), headers=login())
        [newest] = accounts.recorded(1)
        assert newest.track_id == response.headers["x-track-id"], path
        assert (newest.user, newest.action) == ("asha", name)
        assert newest.status == response.status_code


def test_record_says_who_did_what(api: TestClient) -> None:
    upload(api)
    sources(api, login(user="ravi", role=Role.READER))
    api.delete("/documents/note.txt", headers=login(user="ravi", role=Role.READER))
    api.delete("/documents/note.txt", headers=login())
    admin = login(client="ops", user="root", role=Role.ADMIN)
    api.patch("/admin/clients/acme/users/ravi", headers=admin, json={"role": "editor"})
    api.post("/admin/clients/acme/users/ravi/tokens", headers=admin)
    shown = [
        tuple(line[k] for k in ("user", "role", "action", "target", "details", "status"))
        for line in reversed(recorded(api))
    ]
    assert shown == [
        ("asha", "editor", "add document", "note.txt", {}, 200),
        ("ravi", "reader", "ask", None, {"documents": ["note.txt"]}, 200),
        ("ravi", "reader", "delete document", "note.txt", {}, 403),
        ("asha", "editor", "delete document", "note.txt", {}, 204),
        ("root", "admin", "change user", "acme/ravi", {"role": "editor"}, 204),
        ("root", "admin", "create token", "acme/ravi", {}, 200),
    ]


def test_record_has_no_private_text(api: TestClient, tmp_path: Path) -> None:
    body = {"name": "note", "text": "Secret salary words."}
    headers = login()
    api.post("/documents/text", headers=headers, json=body)
    api.post("/ask", headers=headers, json={"question": "How much for Mei?"})
    admin = login(client="ops", user="root", role=Role.ADMIN)
    token = api.post("/admin/clients/acme/users/asha/tokens", headers=admin).json()["token"]
    stored = b"".join(path.read_bytes() for path in tmp_path.glob("accounts.db*"))
    assert b"add document" in stored
    for private in ("Secret salary", "How much", token, headers["Authorization"][7:]):
        assert private.encode() not in stored


def test_nothing_happens_without_a_record(
    api: TestClient, accounts: Accounts, monkeypatch: pytest.MonkeyPatch
) -> None:
    upload(api)

    def fail(*_: object, **__: object) -> None:
        raise StorageError("disk full")

    monkeypatch.setattr(accounts, "start_action", fail)
    assert api.delete("/documents/note.txt", headers=login()).status_code == 503
    assert listed(api, login()) == ["note.txt"]


def test_crashed_action_keeps_its_line(api: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def crash(*_: object) -> None:
        raise RuntimeError("bug")

    monkeypatch.setattr(RagService, "ask", crash)
    assert api.post("/ask", headers=login(), json={"question": "why?"}).status_code == 500
    [line] = recorded(api, action="ask")
    assert line["status"] == 500


def test_record_can_be_narrowed_and_comes_in_pages(
    api: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("docmind.api.routes.record._PAGE_SIZE", 2)
    for name in ("a.txt", "b.txt", "c.txt"):
        upload(api, name=name)
    api.delete("/documents/none", headers=login(client="globex", user="mei"))
    assert [line["target"] for line in recorded(api, client="globex")] == ["none"]
    assert [line["target"] for line in recorded(api, action="add document")] == ["c.txt", "b.txt"]
    assert recorded(api, user="nobody") == recorded(api, since="2999-01-01T00:00:00Z") == []
    assert recorded(api, until="2000-01-01T00:00:00Z") == []
    admin = login(client="ops", user="root", role=Role.ADMIN)
    first = api.get("/admin/record", headers=admin).json()
    second = api.get("/admin/record", headers=admin, params={"before": first["next"]}).json()
    assert [line["target"] for line in first["actions"]] == ["none", "c.txt"]
    assert [line["target"] for line in second["actions"]] == ["b.txt", "a.txt"]
    assert second["next"] is None
