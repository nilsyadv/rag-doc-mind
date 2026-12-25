"""Turn a PDF, DOCX, text file or pasted text into LangChain documents.

Metadata: `source` and `content_hash` always, `page` for PDF, `heading` for DOCX text that
sits under one. Word computes pages only when it renders a file, so DOCX has none.
"""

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
from langchain_core.documents import Document

from docmind.errors import IngestionError
from docmind.logging import get_logger
from docmind.utils import sha256_file

log = get_logger(__name__)

# A DOCX is a zip, so a tiny upload can expand to fill memory.
MAX_DOCX_UNPACKED_BYTES = 200 * 1024 * 1024


def load_file(path: Path, source: str | None = None) -> list[Document]:
    """Load a supported file. `source` is the name to cite, by default the file name."""
    reader = _READERS.get(path.suffix.lower())
    if reader is None:
        supported = ", ".join(SUPPORTED_TYPES)
        raise IngestionError(f"{path.name}: unsupported file type. Supported: {supported}")
    if not path.is_file():
        raise IngestionError(f"{path.name}: file not found")

    documents = reader(path)
    if not documents:
        raise IngestionError(f"{path.name}: no text found. Scanned files need OCR.")
    return _with_origin(documents, source or path.name, sha256_file(path))


def load_text(text: str, source: str) -> list[Document]:
    """Load pasted text. `source` is the name shown in citations."""
    if not source.strip():
        raise IngestionError("pasted text needs a source name")
    if not text.strip():
        raise IngestionError(f"{source}: text is empty")
    content_hash = hashlib.sha256(text.encode()).hexdigest()
    return _with_origin([Document(text.strip())], source.strip(), content_hash)


def _with_origin(documents: list[Document], source: str, content_hash: str) -> list[Document]:
    for document in documents:
        document.metadata.update(source=source, content_hash=content_hash)
    return documents


def _read_pdf(path: Path) -> list[Document]:
    documents: list[Document] = []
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
                    documents.append(Document(text, metadata={"page": number}))
    except (RuntimeError, ValueError, pymupdf.mupdf.FzErrorBase) as err:
        raise IngestionError(f"{path.name}: cannot read PDF") from err

    if 0 < len(documents) < page_count:
        log.warning("pdf_pages_without_text", source=path.name, pages=page_count - len(documents))
    return documents


def _read_docx(path: Path) -> list[Document]:
    try:
        with zipfile.ZipFile(path) as archive:
            unpacked = sum(item.file_size for item in archive.infolist())
        if unpacked > MAX_DOCX_UNPACKED_BYTES:
            raise IngestionError(f"{path.name}: DOCX is too large when unpacked")
        return list(_docx_sections(docx.Document(str(path))))
    # Malformed XML inside the file surfaces as SyntaxError.
    except (zipfile.BadZipFile, OpcError, SyntaxError, KeyError, ValueError) as err:
        raise IngestionError(f"{path.name}: cannot read DOCX") from err


def _docx_sections(document: DocxDocument) -> Iterator[Document]:
    """Start a new document at each heading. The heading stays in the text so it is searchable."""
    metadata: dict[str, str] = {}
    blocks: list[str] = []
    for item in document.iter_inner_content():
        text = _table_text(item) if isinstance(item, Table) else item.text.strip()
        if not text:
            continue
        if isinstance(item, Paragraph) and _is_heading(item):
            if blocks:
                yield Document("\n\n".join(blocks), metadata=metadata)
            metadata, blocks = {"heading": text}, []
        blocks.append(text)
    if blocks:
        yield Document("\n\n".join(blocks), metadata=metadata)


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


def _read_txt(path: Path) -> list[Document]:
    try:
        text = path.read_text(encoding="utf-8-sig").strip()
    except UnicodeDecodeError as err:
        raise IngestionError(f"{path.name}: text file must be UTF-8") from err
    return [Document(text)] if text else []


_READERS: dict[str, Callable[[Path], list[Document]]] = {
    ".docx": _read_docx,
    ".pdf": _read_pdf,
    ".txt": _read_txt,
}

SUPPORTED_TYPES = tuple(sorted(_READERS))
