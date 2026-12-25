import io
from pathlib import Path

import pytest

from docmind import cli
from docmind.cli import main
from docmind.domain import DocumentInfo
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
