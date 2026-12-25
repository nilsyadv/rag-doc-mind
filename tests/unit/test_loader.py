import json
import zipfile
from pathlib import Path

import docx
import pymupdf
import pytest
from langchain_core.documents import Document

from docmind.errors import IngestionError
from docmind.ingestion import loader
from docmind.ingestion.loader import load_file, load_text
from docmind.logging import configure_logging
from docmind.utils import sha256_file


def make_pdf(path: Path, pages: list[str], password: str | None = None) -> Path:
    with pymupdf.open() as pdf:
        for text in pages:
            page = pdf.new_page()
            if text:
                page.insert_text((72, 72), text)
        if password:
            pdf.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw=password)
        else:
            pdf.save(path)
    return path


def located(documents: list[Document]) -> list[tuple[str, dict[str, object]]]:
    """Each text with the metadata that says where in the file it came from."""
    shared = {"source", "content_hash"}
    return [
        (d.page_content, {k: v for k, v in d.metadata.items() if k not in shared})
        for d in documents
    ]


def test_pdf_gives_one_document_per_page(tmp_path: Path) -> None:
    path = make_pdf(tmp_path / "notes.pdf", ["Mean is the average.", "Variance is spread."])
    documents = load_file(path)
    assert {d.metadata["source"] for d in documents} == {"notes.pdf"}
    assert {d.metadata["content_hash"] for d in documents} == {sha256_file(path)}
    assert located(documents) == [
        ("Mean is the average.", {"page": 1}),
        ("Variance is spread.", {"page": 2}),
    ]


def test_file_can_be_given_another_name(tmp_path: Path) -> None:
    documents = load_file(make_pdf(tmp_path / "a.pdf", ["Text"]), source="2025/a.pdf")
    assert documents[0].metadata["source"] == "2025/a.pdf"


def test_pdf_blank_page_keeps_numbering_and_warns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging()
    documents = load_file(make_pdf(tmp_path / "gap.pdf", ["First", "", "Third"]))
    assert [d.metadata["page"] for d in documents] == [1, 3]
    line = json.loads(capsys.readouterr().err)
    assert (line["event"], line["pages"]) == ("pdf_pages_without_text", 1)


def test_pdf_without_text_mentions_ocr(tmp_path: Path) -> None:
    with pytest.raises(IngestionError, match="OCR"):
        load_file(make_pdf(tmp_path / "scan.pdf", [""]))


def test_pdf_with_password_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(IngestionError, match="password"):
        load_file(make_pdf(tmp_path / "locked.pdf", ["Secret"], password="test"))  # noqa: S106


def test_docx_splits_by_heading_and_keeps_table_in_order(tmp_path: Path) -> None:
    document = docx.Document()
    document.add_paragraph("Intro text.")
    document.add_heading("Averages", level=1)
    document.add_paragraph("Mean and median.")
    table = document.add_table(rows=2, cols=2)
    for cell, value in zip(
        [*table.rows[0].cells, *table.rows[1].cells], ["Name", "Value", "Mean", "4"], strict=True
    ):
        cell.text = value
    document.add_paragraph("After the table.")
    path = tmp_path / "notes.docx"
    document.save(str(path))

    assert located(load_file(path)) == [
        ("Intro text.", {}),
        (
            "Averages\n\nMean and median.\n\nName | Value\nMean | 4\n\nAfter the table.",
            {"heading": "Averages"},
        ),
    ]


def test_docx_merged_cell_appears_once(tmp_path: Path) -> None:
    document = docx.Document()
    table = document.add_table(rows=1, cols=3)
    table.cell(0, 0).merge(table.cell(0, 1)).text = "Wide"
    table.cell(0, 2).text = "Last"
    path = tmp_path / "merged.docx"
    document.save(str(path))
    assert located(load_file(path)) == [("Wide | Last", {})]


def test_docx_that_unpacks_too_large_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "big.docx"
    docx.Document().save(str(path))
    monkeypatch.setattr(loader, "MAX_DOCX_UNPACKED_BYTES", 10)
    with pytest.raises(IngestionError, match="too large"):
        load_file(path)


@pytest.mark.parametrize("body", [None, b"<broken"])
def test_docx_with_damaged_body_is_rejected(tmp_path: Path, body: bytes | None) -> None:
    good, bad = tmp_path / "good.docx", tmp_path / "bad.docx"
    docx.Document().save(str(good))
    with zipfile.ZipFile(good) as source, zipfile.ZipFile(bad, "w") as target:
        for name in source.namelist():
            content = body if name == "word/document.xml" else source.read(name)
            if content is not None:
                target.writestr(name, content)
    with pytest.raises(IngestionError, match="cannot read DOCX"):
        load_file(bad)


def test_txt_file_drops_byte_order_mark(tmp_path: Path) -> None:
    path = tmp_path / "Notes.TXT"
    path.write_bytes(b"\xef\xbb\xbf  caf\xc3\xa9 notes\n")
    assert located(load_file(path)) == [("café notes", {})]


def test_txt_file_must_be_utf8(tmp_path: Path) -> None:
    path = tmp_path / "latin.txt"
    path.write_bytes("café".encode("latin-1"))
    with pytest.raises(IngestionError, match="UTF-8"):
        load_file(path)


@pytest.mark.parametrize("name", ["fake.pdf", "fake.docx"])
@pytest.mark.parametrize("content", [b"", b"just some plain text"])
def test_wrong_content_for_extension_is_rejected(tmp_path: Path, name: str, content: bytes) -> None:
    path = tmp_path / name
    path.write_bytes(content)
    with pytest.raises(IngestionError, match=name):
        load_file(path)


@pytest.mark.parametrize("name", ["old.doc", "photo.png", "noextension"])
def test_unsupported_type_lists_supported_ones(tmp_path: Path, name: str) -> None:
    with pytest.raises(IngestionError, match=r"Supported: \.docx, \.pdf, \.txt"):
        load_file(tmp_path / name)


def test_missing_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(IngestionError, match="not found"):
        load_file(tmp_path / "missing.pdf")


def test_pasted_text_becomes_one_document() -> None:
    documents = load_text("  A long paragraph.\n\nAnother one.  ", source="my notes")
    assert documents[0].metadata["source"] == "my notes"
    assert located(documents) == [("A long paragraph.\n\nAnother one.", {})]


def test_pasted_text_hash_follows_content() -> None:
    def content_hash(text: str, source: str) -> str:
        return str(load_text(text, source)[0].metadata["content_hash"])

    assert content_hash("one", "a") == content_hash("one", "b")
    assert content_hash("one", "a") != content_hash("two", "a")


@pytest.mark.parametrize(("text", "source"), [("  \n", "notes"), ("content", "  ")])
def test_pasted_text_needs_content_and_source(text: str, source: str) -> None:
    with pytest.raises(IngestionError):
        load_text(text, source)
