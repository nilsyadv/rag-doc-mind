"""Turn a PDF, DOCX, text file or pasted text into one common shape."""

import hashlib
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path

import docx
import pymupdf
from docx.document import Document as DocxDocument
from docx.opc.exceptions import OpcError
from docx.table import Table
from docx.text.paragraph import Paragraph

from docmind.domain import LoadedDocument, Section
from docmind.errors import IngestionError
from docmind.logging import get_logger
from docmind.utils import sha256_file

log = get_logger(__name__)

# A DOCX is a zip, so a tiny upload can expand to fill memory.
MAX_DOCX_UNPACKED_BYTES = 200 * 1024 * 1024


def load_file(path: Path) -> LoadedDocument:
    """Load a supported file. Raises IngestionError if it cannot be read."""
    reader = _READERS.get(path.suffix.lower())
    if reader is None:
        supported = ", ".join(sorted(_READERS))
        raise IngestionError(f"{path.name}: unsupported file type. Supported: {supported}")
    if not path.is_file():
        raise IngestionError(f"{path.name}: file not found")

    sections = tuple(reader(path))
    if not sections:
        raise IngestionError(f"{path.name}: no text found. Scanned files need OCR.")
    return LoadedDocument(path.name, sha256_file(path), sections)


def load_text(text: str, source: str) -> LoadedDocument:
    """Load pasted text. `source` is the name shown in citations."""
    if not source.strip():
        raise IngestionError("pasted text needs a source name")
    if not text.strip():
        raise IngestionError(f"{source}: text is empty")
    content_hash = hashlib.sha256(text.encode()).hexdigest()
    return LoadedDocument(source.strip(), content_hash, (Section(text.strip()),))


def _read_pdf(path: Path) -> list[Section]:
    sections: list[Section] = []
    try:
        with pymupdf.open(path) as pdf:  # type: ignore[no-untyped-call]
            if not pdf.is_pdf:
                raise IngestionError(f"{path.name}: not a PDF file")
            if pdf.needs_pass:
                raise IngestionError(f"{path.name}: PDF is password protected")
            page_count = pdf.page_count
            for number, page in enumerate(pdf, start=1):
                text = page.get_text().strip()
                if text:
                    sections.append(Section(text, page=number))
    except (RuntimeError, ValueError, pymupdf.mupdf.FzErrorBase) as err:
        raise IngestionError(f"{path.name}: cannot read PDF") from err

    if 0 < len(sections) < page_count:
        log.warning("pdf_pages_without_text", source=path.name, pages=page_count - len(sections))
    return sections


def _read_docx(path: Path) -> list[Section]:
    try:
        with zipfile.ZipFile(path) as archive:
            unpacked = sum(item.file_size for item in archive.infolist())
        if unpacked > MAX_DOCX_UNPACKED_BYTES:
            raise IngestionError(f"{path.name}: DOCX is too large when unpacked")
        return list(_docx_sections(docx.Document(str(path))))
    # Malformed XML inside the file surfaces as SyntaxError.
    except (zipfile.BadZipFile, OpcError, SyntaxError, KeyError, ValueError) as err:
        raise IngestionError(f"{path.name}: cannot read DOCX") from err


def _docx_sections(document: DocxDocument) -> Iterator[Section]:
    """Start a new section at each heading. The heading stays in the text so it is searchable."""
    heading: str | None = None
    blocks: list[str] = []
    for item in document.iter_inner_content():
        text = _table_text(item) if isinstance(item, Table) else item.text.strip()
        if not text:
            continue
        if isinstance(item, Paragraph) and _is_heading(item):
            if blocks:
                yield Section("\n\n".join(blocks), heading=heading)
            heading, blocks = text, []
        blocks.append(text)
    if blocks:
        yield Section("\n\n".join(blocks), heading=heading)


def _is_heading(paragraph: Paragraph) -> bool:
    name = paragraph.style.name if paragraph.style else None
    return name is not None and (name == "Title" or name.startswith("Heading"))


def _table_text(table: Table) -> str:
    lines: list[str] = []
    for row in table.rows:
        # A merged cell is returned once per column it spans, so keep each only once.
        cells = {id(cell._tc): " ".join(cell.text.split()) for cell in row.cells}
        if any(cells.values()):
            lines.append(" | ".join(cells.values()))
    return "\n".join(lines)


def _read_txt(path: Path) -> list[Section]:
    try:
        text = path.read_text(encoding="utf-8-sig").strip()
    except UnicodeDecodeError as err:
        raise IngestionError(f"{path.name}: text file must be UTF-8") from err
    return [Section(text)] if text else []


_READERS: dict[str, Callable[[Path], list[Section]]] = {
    ".docx": _read_docx,
    ".pdf": _read_pdf,
    ".txt": _read_txt,
}
