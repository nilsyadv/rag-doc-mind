import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import jwt
import pytest
from fakes import FakeSparse
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.exceptions import ModelAPIError, ModelAuthenticationError
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from qdrant_client import QdrantClient

from docmind.api.app import create_app
from docmind.api.auth import Identity, Role, TokenAuth
from docmind.api.deps import Services
from docmind.domain import ModelAnswer
from docmind.errors import ConfigError, StorageError
from docmind.generation.generator import Generator
from docmind.index import ChunkStore
from docmind.ingestion.chunker import Chunker
from docmind.ingestion.pipeline import IngestPipeline
from docmind.logging import configure_logging
from docmind.rag import RagService
from docmind.retrieval.rerank import Reranker
from docmind.retrieval.retriever import Retriever

pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")

SECRET = "test-secret-" * 3
AUTH = TokenAuth(SECRET, timedelta(hours=1))

type Headers = dict[str, str]


class FakeLlm:
    """Cites the first source, and remembers what it was sent."""

    def __init__(self) -> None:
        self.sent: list[str] = []
        self.error: Exception | None = None

    def __call__(self, messages: list[Any]) -> dict[str, Any]:
        if self.error:
            raise self.error
        self.sent.append(messages[1].content)
        parsed = ModelAnswer(found=True, answer="Yes. [1]", confidence="high", citations=[1])
        return {"raw": AIMessage(""), "parsed": parsed}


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
        auth=AUTH,
        store=store,
        pipeline=IngestPipeline(Chunker(lambda t: len(t.split()), 50, 20, 0), store),
        rag=RagService(
            Retriever(store, reranker, 20), Generator(RunnableLambda(llm), pause=lambda _: None)
        ),
        max_upload_bytes=5000,
    )
    return TestClient(create_app(services), raise_server_exceptions=False)


def login(client: str = "acme", user: str = "asha", role: Role = Role.EDITOR) -> Headers:
    token = AUTH.create(Identity(client=client, user=user, role=role))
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
        "text": "Yes. [1]",
        "confidence": "high",
        "citations": [{"number": 1, "source": "note.txt", "place": "note.txt"}],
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
]


@pytest.mark.parametrize("call", CALLS[:3], ids=["upload", "text", "delete"])
def test_readers_cannot_change_documents(
    api: TestClient, call: Callable[[TestClient, Headers], Any]
) -> None:
    assert call(api, login(role=Role.READER)).status_code == 403


def signed(secret: str = SECRET, algorithm: str = "HS256", **changes: Any) -> str:
    expires = datetime.now(UTC) + timedelta(hours=1)
    claims = {"client": "acme", "sub": "asha", "role": "editor", "exp": expires, **changes}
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
    "no role": signed(role=None),
    "unknown role": signed(role="admin"),
}


@pytest.mark.parametrize("token", BAD_TOKENS.values(), ids=BAD_TOKENS.keys())
def test_bad_token_is_refused(api: TestClient, token: str) -> None:
    assert api.post("/ask", json={"question": "why?"}, headers=login()).status_code == 200
    response = CALLS[3](api, {"Authorization": f"Bearer {token}"})
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize("call", CALLS, ids=["upload", "text", "delete", "ask"])
def test_every_endpoint_needs_a_token(
    api: TestClient, call: Callable[[TestClient, Headers], Any]
) -> None:
    assert call(api, {}).status_code == 401


def test_short_secret_is_refused() -> None:
    with pytest.raises(ConfigError, match="32"):
        TokenAuth("short", timedelta(hours=1))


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


def test_busy_model_asks_the_caller_to_wait(api: TestClient, llm: FakeLlm) -> None:
    upload(api)
    llm.error = ModelAPIError("secret details")
    response = CALLS[3](api, login())
    assert response.status_code == 503
    assert response.headers["retry-after"] == "60"
    assert response.json() == {"detail": "the answer model is busy, try again in a minute"}


def test_health_needs_no_token(
    api: TestClient, store: ChunkStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert api.get("/health").status_code == 200
    monkeypatch.setattr(store, "is_up", lambda: False)
    assert api.get("/health").status_code == 503


def test_log_has_the_result_but_no_content(
    api: TestClient, capfd: pytest.CaptureFixture[str]
) -> None:
    configure_logging()
    upload(api, "salary.txt", b"Private words.")
    headers = login()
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
    assert requests[1]["request_id"] == response.headers["x-request-id"]
    answered = next(line for line in lines if line["event"] == "question_answered")
    assert answered["request_id"] == requests[1]["request_id"]
    for private in ("Private words", "How much", headers["Authorization"][7:]):
        assert private not in printed
