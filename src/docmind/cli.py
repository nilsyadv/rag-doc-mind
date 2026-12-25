"""The `docmind` command."""

import argparse
import sys
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from textwrap import shorten

from langchain_core.documents import Document
from pydantic import ValidationError

from docmind.config import Settings, get_settings
from docmind.domain import Access, DocumentInfo, SearchFilter
from docmind.errors import DocMindError, IngestionError
from docmind.ingestion.loader import SUPPORTED_TYPES
from docmind.ingestion.pipeline import IngestPipeline, Outcome, open_pipeline
from docmind.logging import configure_logging
from docmind.retrieval.retriever import open_retriever

STDIN = "-"
_PREVIEW_CHARS = 300

type Command = Callable[[Settings], int]


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        run = _prepare_search(args) if args.command == "search" else _prepare_ingest(args)
    except ValidationError:
        parser.error("names, types and tags must not be blank")
    except ValueError as err:
        parser.error(str(err))

    try:
        settings = get_settings()
        configure_logging(settings.log_level)
        return run(settings)
    except DocMindError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1


def _prepare_ingest(args: argparse.Namespace) -> Command:
    if (args.paths == [STDIN]) != (args.name is not None):
        raise ValueError(f"--name goes with pasted text, which is read when the path is {STDIN}")
    info = DocumentInfo(
        client=args.client, allowed_users=args.user, doc_type=args.type, tags=args.tag
    )

    def run(settings: Settings) -> int:
        if args.name is not None:
            return _ingest_text(open_pipeline(settings), args.name, info)
        files = _find_files([Path(path) for path in args.paths])
        return _ingest_files(open_pipeline(settings), files, info)

    return run


def _prepare_search(args: argparse.Namespace) -> Command:
    access = Access(client=args.client, user=args.user)
    where = SearchFilter(source=args.source, doc_type=args.type, tags=args.tag)

    def run(settings: Settings) -> int:
        chunks = open_retriever(settings).search(args.question, access, where)
        for chunk in chunks:
            print(f"{chunk.metadata['relevance']:.5f}  {_place(chunk)}")
            print(f"        {shorten(chunk.page_content, _PREVIEW_CHARS, placeholder=' ...')}")
        if not chunks:
            print("nothing relevant found")
        return 0

    return run


def _place(chunk: Document) -> str:
    """Where to find the chunk, such as `report.pdf, pages 2-3`."""
    source, heading = chunk.metadata["source"], chunk.metadata.get("heading")
    first, last = chunk.metadata.get("page_start"), chunk.metadata.get("page_end")
    if first is not None:
        return f"{source}, page {first}" if first == last else f"{source}, pages {first}-{last}"
    return f"{source}, {heading}" if heading else str(source)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="docmind")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")
    ingest = commands.add_parser("ingest", help="save documents so they can be searched")
    ingest.add_argument(
        "paths", nargs="+", metavar="path", help=f"files or folders, or {STDIN} for pasted text"
    )
    ingest.add_argument("--client", required=True, help="who the documents belong to")
    ingest.add_argument(
        "--user", action="append", help="may see them; repeat for more (default: whole client)"
    )
    ingest.add_argument("--type", help="document type, such as policy")
    ingest.add_argument("--tag", action="append", default=[], help="repeat for more")
    ingest.add_argument("--name", help="name of pasted text, shown in citations")

    search = commands.add_parser("search", help="show the parts of documents that match a question")
    search.add_argument("question")
    search.add_argument("--client", required=True, help="whose documents to search")
    search.add_argument("--user", required=True, help="who is asking")
    search.add_argument("--source", help="only this document")
    search.add_argument("--type", help="only this document type")
    search.add_argument("--tag", action="append", default=[], help="repeat to allow any of several")
    return parser


def _find_files(paths: list[Path]) -> dict[str, Path]:
    """Files by the name to cite. Those in a folder are named by their path inside it."""
    files: dict[str, Path] = {}
    for path in paths:
        found = {path.name: path}
        if path.is_dir():
            inside = {item.relative_to(path): item for item in sorted(path.rglob("*"))}
            found = {
                name.as_posix(): item for name, item in inside.items() if _is_document(name, item)
            }
        for name, item in found.items():
            if name in files and files[name].resolve() != item.resolve():
                raise IngestionError(
                    f"{files[name]} and {item} would both be saved as {name}. "
                    "Ingest the folder that contains both."
                )
            files[name] = item
    if not files:
        raise IngestionError(f"no documents found. Supported: {', '.join(SUPPORTED_TYPES)}")
    return files


def _is_document(name: Path, item: Path) -> bool:
    # Word leaves "~$name.docx" lock files beside open documents.
    hidden = any(part.startswith((".", "~$")) for part in name.parts)
    return item.is_file() and not hidden and name.suffix.lower() in SUPPORTED_TYPES


def _ingest_files(pipeline: IngestPipeline, files: dict[str, Path], info: DocumentInfo) -> int:
    failed = 0
    for name, path in files.items():
        failed += _report(name, partial(pipeline.ingest_file, path, info, name))
    return 1 if failed else 0


def _ingest_text(pipeline: IngestPipeline, name: str, info: DocumentInfo) -> int:
    text = sys.stdin.read()
    return _report(name, partial(pipeline.ingest_text, text, name, info))


def _report(name: str, ingest: Callable[[], Outcome]) -> int:
    """Print the result. A document that cannot be read counts as one failure."""
    try:
        print(f"{ingest():<9}  {name}")
    except IngestionError as err:
        print(f"{'failed':<9}  {err}")
        return 1
    return 0
