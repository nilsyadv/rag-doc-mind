import io
from datetime import timedelta
from pathlib import Path

import pytest
from langchain_core.documents import Document

from docmind import cli
from docmind.accounts import Accounts
from docmind.api.auth import Identity, TokenAuth
from docmind.cli import main
from docmind.domain import (
    NOT_FOUND,
    Access,
    Answer,
    CheckedStatement,
    Citation,
    DocumentInfo,
    Role,
    SearchFilter,
)
from docmind.errors import IngestionError, StorageError
from docmind.ingestion.pipeline import Outcome


class FakePipeline:
    def __init__(self) -> None:
        self.calls: list[tuple[str, DocumentInfo]] = []
        self.texts: list[str] = []
        self.storage_down = False

    def ingest_file(self, path: Path, info: DocumentInfo, source: str) -> Outcome:
        self.calls.append((source, info))
        if self.storage_down:
            raise StorageError("cannot save")
        if "bad" in source:
            raise IngestionError(f"{source}: cannot read PDF")
        return Outcome.UNCHANGED if "same" in source else Outcome.SAVED

    def ingest_text(self, text: str, source: str, info: DocumentInfo) -> Outcome:
        self.calls.append((source, info))
        self.texts.append(text)
        return Outcome.SAVED


@pytest.fixture
def pipeline(monkeypatch: pytest.MonkeyPatch) -> FakePipeline:
    fake = FakePipeline()
    monkeypatch.setattr(cli, "open_pipeline", lambda _settings: fake)
    return fake


def make_files(folder: Path, *names: str) -> Path:
    for name in names:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    return folder


def test_folder_takes_documents_by_their_path_inside_it(
    pipeline: FakePipeline, tmp_path: Path
) -> None:
    names = ["2025/report.pdf", "2026/report.PDF", "note.txt", "photo.png"]
    folder = make_files(tmp_path / "docs", *names, "~$open.docx", ".git/x.txt")
    assert main(["ingest", str(folder), "--client", "acme"]) == 0
    assert [name for name, _ in pipeline.calls] == names[:3]


def test_options_become_document_details(pipeline: FakePipeline, tmp_path: Path) -> None:
    file = str(make_files(tmp_path, "a.pdf") / "a.pdf")
    options = ["--client", "acme", "--user", "asha", "--user", "ravi", "--type", "policy"]
    main(["ingest", file, *options, "--tag", "hr"])
    main(["ingest", file, "--client", "acme"])
    assert pipeline.calls == [
        (
            "a.pdf",
            DocumentInfo(
                client="acme", allowed_users=("asha", "ravi"), doc_type="policy", tags=("hr",)
            ),
        ),
        ("a.pdf", DocumentInfo(client="acme")),
    ]


def test_bad_file_is_reported_and_the_rest_continue(
    pipeline: FakePipeline, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = make_files(tmp_path / "docs", "bad.pdf", "new.pdf", "same.pdf")
    assert main(["ingest", str(folder), "--client", "acme"]) == 1
    assert capsys.readouterr().out.splitlines() == [
        "failed     bad.pdf: cannot read PDF",
        "saved      new.pdf",
        "unchanged  same.pdf",
    ]


def test_storage_failure_stops_at_once(
    pipeline: FakePipeline, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pipeline.storage_down = True
    folder = make_files(tmp_path / "docs", "a.pdf", "b.pdf")
    assert main(["ingest", str(folder), "--client", "acme"]) == 1
    assert len(pipeline.calls) == 1
    assert "cannot save" in capsys.readouterr().err


def test_pasted_text_is_read_from_input(
    pipeline: FakePipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("A long paragraph."))
    assert main(["ingest", "-", "--name", "my note", "--client", "acme"]) == 0
    assert pipeline.texts == ["A long paragraph."]
    assert pipeline.calls[0][0] == "my note"


def test_two_files_with_one_name_are_rejected(
    pipeline: FakePipeline, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    make_files(tmp_path, "x/report.pdf", "y/report.pdf")
    assert main(["ingest", f"{tmp_path}/x", f"{tmp_path}/y", "--client", "acme"]) == 1
    assert "both be saved as report.pdf" in capsys.readouterr().err
    assert pipeline.calls == []


def test_folder_without_documents_is_reported(
    pipeline: FakePipeline, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["ingest", str(tmp_path), "--client", "acme"]) == 1
    assert "no documents found" in capsys.readouterr().err


@pytest.mark.parametrize(
    "arguments",
    [
        ["a.pdf"],
        ["a.pdf", "--client", " "],
        ["a.pdf", "--client", "acme", "--user", ""],
        ["-", "--client", "acme"],
        ["a.pdf", "--client", "acme", "--name", "note"],
    ],
    ids=["no client", "blank client", "blank user", "text without name", "name without text"],
)
def test_wrong_options_are_rejected(pipeline: FakePipeline, arguments: list[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(["ingest", *arguments])
    assert stopped.value.code == 2
    assert pipeline.calls == []


class FakeRetriever:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Access, SearchFilter]] = []
        self.found: list[Document] = []

    def search(self, question: str, access: Access, where: SearchFilter) -> list[Document]:
        self.calls.append((question, access, where))
        return self.found


@pytest.fixture
def retriever(monkeypatch: pytest.MonkeyPatch) -> FakeRetriever:
    fake = FakeRetriever()
    monkeypatch.setattr(cli, "open_retriever", lambda _settings: fake)
    return fake


def test_search_passes_who_is_asking_and_the_filters(retriever: FakeRetriever) -> None:
    options = ["--source", "a.pdf", "--type", "policy", "--tag", "hr", "--tag", "tax"]
    assert main(["search", "why?", "--client", "acme", "--user", "asha", *options]) == 0
    where = SearchFilter(source="a.pdf", doc_type="policy", tags=("hr", "tax"))
    assert retriever.calls == [("why?", Access(client="acme", user="asha"), where)]


def test_search_shows_relevance_and_place(
    retriever: FakeRetriever, capsys: pytest.CaptureFixture[str]
) -> None:
    places = [
        {"source": "a.pdf", "page_start": 2, "page_end": 3},
        {"source": "b.pdf", "page_start": 4, "page_end": 4},
        {"source": "c.docx", "heading": "Refunds"},
        {"source": "note"},
    ]
    retriever.found = [Document("Some\ntext", metadata={**p, "relevance": 0.5}) for p in places]
    main(["search", "why?", "--client", "acme", "--user", "asha"])
    lines = capsys.readouterr().out.splitlines()
    assert lines[::2] == [
        "0.50000  a.pdf, pages 2-3",
        "0.50000  b.pdf, page 4",
        "0.50000  c.docx, Refunds",
        "0.50000  note",
    ]
    assert lines[1].strip() == "Some text"


def test_search_says_when_nothing_is_relevant(
    retriever: FakeRetriever, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["search", "why?", "--client", "acme", "--user", "asha"]) == 0
    assert capsys.readouterr().out == "nothing relevant found\n"


@pytest.mark.parametrize("who", [["--client", "acme"], ["--client", "acme", "--user", " "]])
def test_search_needs_to_know_who_is_asking(retriever: FakeRetriever, who: list[str]) -> None:
    with pytest.raises(SystemExit):
        main(["search", "why?", *who])
    assert retriever.calls == []


class FakeService:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Access, SearchFilter]] = []
        self.reply = NOT_FOUND

    def ask(self, question: str, access: Access, where: SearchFilter) -> Answer:
        self.calls.append((question, access, where))
        return self.reply


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch) -> FakeService:
    fake = FakeService()
    monkeypatch.setattr(cli, "build_service", lambda _settings: fake)
    return fake


YES = (CheckedStatement(text="Yes.", citations=(2,)),)


def test_ask_prints_the_answer_and_its_sources(
    service: FakeService, capsys: pytest.CaptureFixture[str]
) -> None:
    citation = Citation(number=2, source="a.pdf", place="a.pdf, page 4", quotes=("Yes, it is.",))
    service.reply = Answer(found=True, statements=YES, confidence="high", citations=(citation,))
    assert main(["ask", "why?", "--client", "acme", "--user", "asha", "--tag", "hr"]) == 0
    assert capsys.readouterr().out == (
        'Yes. [2]\n\nSources\n[2] a.pdf, page 4\n    "Yes, it is."\n'
    )
    asha = Access(client="acme", user="asha")
    assert service.calls == [("why?", asha, SearchFilter(tags=("hr",)))]


def test_ask_says_when_the_answer_is_partial(
    service: FakeService, capsys: pytest.CaptureFixture[str]
) -> None:
    service.reply = Answer(found=True, statements=YES, partial=True)
    assert main(["ask", "why?", "--client", "acme", "--user", "asha"]) == 0
    assert "answer only part of the question" in capsys.readouterr().out


def test_ask_says_when_there_is_no_answer(
    service: FakeService, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["ask", "why?", "--client", "acme", "--user", "asha"]) == 0
    assert capsys.readouterr().out == "not found in your documents\n"


def test_token_is_only_for_a_known_user(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    secret = "s" * 32
    monkeypatch.setenv("DOCMIND_AUTH_SECRET", secret)
    monkeypatch.setenv("DOCMIND_DATA_DIR", str(tmp_path))
    asha = ["--client", "acme", "--user", "asha"]
    assert main(["token", *asha]) == 1
    assert "no such user" in capsys.readouterr().err

    accounts = Accounts(tmp_path / "accounts.db")
    for role in (Role.READER, Role.EDITOR):
        assert main(["user", *asha, "--role", role]) == 0
        capsys.readouterr()
        assert main(["token", *asha]) == 0
        identity = TokenAuth(secret, timedelta(hours=1), accounts).verify(
            capsys.readouterr().out.strip()
        )
        assert identity == Identity(client="acme", user="asha", role=role)


def test_user_command_lets_a_locked_out_user_in_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("DOCMIND_DATA_DIR", str(tmp_path))
    root = ["user", "--client", "ops", "--user", "root", "--role", "admin"]
    main(root)
    accounts = Accounts(tmp_path / "accounts.db")
    accounts.change_user("ops", "root", active=False)
    accounts.set_client_active("ops", False)
    assert accounts.find_login("ops", "root") is None
    assert main(root) == 0
    assert accounts.find_login("ops", "root")


def test_everyone_is_not_a_user_name(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["user", "--client", "acme", "--user", "*"])
    assert "letters" in capsys.readouterr().err


def test_token_needs_a_secret(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("DOCMIND_DATA_DIR", str(tmp_path))
    assert main(["token", "--client", "acme", "--user", "asha"]) == 1
    assert "DOCMIND_AUTH_SECRET" in capsys.readouterr().err


def test_user_and_token_commands_are_recorded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("DOCMIND_AUTH_SECRET", "s" * 32)
    monkeypatch.setenv("DOCMIND_DATA_DIR", str(tmp_path))
    main(["user", "--client", "ops", "--user", "root", "--role", "admin"])
    main(["token", "--client", "ops", "--user", "root"])
    main(["token", "--client", "ops", "--user", "nobody"])
    lines = Accounts(tmp_path / "accounts.db").recorded(10)
    assert [(line.user, line.action, line.target, line.status) for line in lines] == [
        ("(terminal)", "create token", "ops/nobody", None),
        ("(terminal)", "create token", "ops/root", 200),
        ("(terminal)", "add or change user", "ops/root", 200),
    ]
    assert lines[2].details == {"role": "admin"}
