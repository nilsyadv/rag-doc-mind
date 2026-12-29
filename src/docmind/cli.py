"""The `docmind` command."""

import argparse
import sys
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from textwrap import shorten

from pydantic import TypeAdapter, ValidationError

from docmind.accounts import AccountName, Accounts, RecordLine, open_accounts
from docmind.api.auth import load_auth
from docmind.config import Settings, get_settings
from docmind.database.ask import load_data_service
from docmind.database.queries import money
from docmind.database.shop import SAMPLE_CLIENTS, Row
from docmind.domain import Access, Answer, DocumentInfo, Role, SearchFilter
from docmind.email.summary import MAX_EMAILS, load_summarizer
from docmind.errors import AccountExistsError, DocMindError, IngestionError
from docmind.ingestion.loader import SUPPORTED_TYPES
from docmind.ingestion.pipeline import IngestPipeline, Outcome, open_pipeline
from docmind.logging import configure_logging, track
from docmind.rag import build_service
from docmind.retrieval.retriever import open_retriever
from docmind.utils import place_of
from docmind.web.ask import load_web_service

STDIN = "-"
_PREVIEW_CHARS = 300

type Command = Callable[[Settings], int]


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        run = _PREPARE[args.command](args)
    except ValidationError:
        parser.error("names, types and tags must not be blank")
    except ValueError as err:
        parser.error(str(err))

    try:
        settings = get_settings()
        configure_logging(settings.log_level)
        with track():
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
        files = find_files([Path(path) for path in args.paths])
        return _ingest_files(open_pipeline(settings), files, info)

    return run


def _prepare_search(args: argparse.Namespace) -> Command:
    access, where = _who_and_where(args)

    def run(settings: Settings) -> int:
        chunks = open_retriever(settings).search(args.question, access, where)
        for chunk in chunks:
            print(f"{chunk.metadata['relevance']:.5f}  {place_of(chunk.metadata)}")
            print(f"        {shorten(chunk.page_content, _PREVIEW_CHARS, placeholder=' ...')}")
        if not chunks:
            print("nothing relevant found")
        return 0

    return run


def _prepare_ask(args: argparse.Namespace) -> Command:
    access, where = _who_and_where(args)

    def run(settings: Settings) -> int:
        answer = build_service(settings).ask(args.question, access, where)
        if not answer.found:
            print("not found in your documents")
            return 0
        _print_answer(answer, "your documents answer")
        return 0

    return run


def _prepare_ask_web(args: argparse.Namespace) -> Command:
    def run(settings: Settings) -> int:
        answer = load_web_service(settings).ask(args.question, args.news, args.site)
        if not answer.found:
            print("not found on the web pages searched")
            return 0
        print("From the web, not from your documents. A page can be wrong.\n")
        _print_answer(answer, "these pages answer")
        return 0

    return run


def _print_answer(answer: Answer, sources_answer: str) -> None:
    print(
        " ".join(
            f"{statement.text} {''.join(f'[{number}]' for number in statement.citations)}"
            for statement in answer.statements
        )
    )
    if answer.partial:
        print(f"({sources_answer} only part of the question)")
    print("\nSources")
    for citation in answer.citations:
        print(f"[{citation.number}] {citation.place}")
        for quote in citation.quotes:
            print(f'    "{quote}"')


def _prepare_ask_data(args: argparse.Namespace) -> Command:
    def run(settings: Settings) -> int:
        answer = load_data_service(settings).ask(args.question, args.client)
        if not answer.found:
            print("not found in the database" + (f": {answer.problem}" if answer.problem else ""))
            return 0
        print(answer.text)
        if len(answer.rows) > 1:
            print()
            for row in answer.rows:
                print("  " + "  ".join(_shown(row)))
        if answer.partial:
            print("(there are more rows than these)")
        values = ", ".join(f"{name}: {value}" for name, value in answer.values.items())
        print(f"\nQuery: {answer.query}" + (f" ({values})" if values else ""))
        return 0

    return run


def _prepare_email_summary(args: argparse.Namespace) -> Command:
    if not 1 <= args.days <= _MAX_DAYS:
        raise ValueError(f"use 1 to {_MAX_DAYS} days")

    def run(settings: Settings) -> int:
        summaries = load_summarizer(settings).summarize(args.days)
        for summary in summaries.emails:
            email = summary.email
            print(f"{email.subject} ({email.sender}, {email.received_on})")
            for point in summary.points:
                print(f"  - {point.text}")
                for quote in point.quotes:
                    print(f'      "{quote}"')
            if not summary.points:
                print("  no summary that the email proves, please read it yourself")
            if summary.cut:
                print("  (long email, only its start was read)")
            print()
        if not summaries.emails:
            print(f"no emails in the last {args.days} days")
        if summaries.left_out:
            print(f"only the newest {MAX_EMAILS}, {summaries.left_out} older ones were left out")
        return 0

    return run


def _shown(row: Row) -> list[str]:
    return [
        money(value) if name.endswith("_cents") else f"{name.replace('_', ' ')} {value}"
        for name, value in row.items()
    ]


def _who_and_where(args: argparse.Namespace) -> tuple[Access, SearchFilter]:
    access = Access(client=args.client, user=args.user)
    return access, SearchFilter(source=args.source, doc_type=args.type, tags=args.tag)


# The record keeps HTTP results, and this one means that it worked.
_DONE = 200
_MAX_DAYS = 90


def _start_action(accounts: Accounts, client: str, user: str, action: str) -> RecordLine:
    # No user can have this name, because of its brackets.
    return accounts.start_action(client, "(terminal)", None, action, f"{client}/{user}")


def _prepare_user(args: argparse.Namespace) -> Command:
    try:
        client, user = TypeAdapter(tuple[AccountName, AccountName]).validate_python(
            (args.client, args.user)
        )
    except ValidationError:
        raise ValueError("use letters, digits, spaces and . _ @ + - in names") from None
    role = Role(args.role)

    def run(settings: Settings) -> int:
        accounts = open_accounts(settings)
        line = _start_action(accounts, client, user, "add or change user")
        line.describe(role=role)
        try:
            accounts.add_client(client)
        except AccountExistsError:
            accounts.set_client_active(client, True)
        try:
            accounts.add_user(client, user, role)
        except AccountExistsError:
            accounts.change_user(client, user, role, active=True)
        line.finish(_DONE)
        print(f"{user} of {client} can log in as {role}")
        return 0

    return run


def _prepare_token(args: argparse.Namespace) -> Command:
    def run(settings: Settings) -> int:
        accounts = open_accounts(settings)
        auth = load_auth(settings, accounts)
        line = _start_action(accounts, args.client, args.user, "create token")
        token = auth.create(args.client, args.user)
        line.finish(_DONE)
        print(token)
        return 0

    return run


_PREPARE = {
    "ingest": _prepare_ingest,
    "search": _prepare_search,
    "ask": _prepare_ask,
    "ask-data": _prepare_ask_data,
    "ask-web": _prepare_ask_web,
    "email-summary": _prepare_email_summary,
    "user": _prepare_user,
    "token": _prepare_token,
}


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

    questions = {
        "search": "show the parts of documents that match a question",
        "ask": "answer a question, with sources",
    }
    for name, purpose in questions.items():
        command = commands.add_parser(name, help=purpose)
        command.add_argument("question")
        command.add_argument("--client", required=True, help="whose documents to search")
        command.add_argument("--user", required=True, help="who is asking")
        command.add_argument("--source", help="only this document")
        command.add_argument("--type", help="only this document type")
        command.add_argument(
            "--tag", action="append", default=[], help="repeat to allow any of several"
        )

    data = commands.add_parser("ask-data", help="answer a question from the sample database")
    data.add_argument("question")
    data.add_argument("--client", required=True, choices=SAMPLE_CLIENTS)

    web = commands.add_parser("ask-web", help="answer a question from the web, with Tavily")
    web.add_argument("question", help="is sent to Tavily, so write nothing private")
    web.add_argument("--news", action="store_true", help="only news of the last month")
    web.add_argument("--site", help="only this site, such as example.com")

    emails = commands.add_parser("email-summary", help="summarise the made-up mailbox")
    emails.add_argument("--days", type=int, default=7)

    user = commands.add_parser("user", help="let a user log in, or change their role")
    user.add_argument("--client", required=True, help="added if it is new, turned on if it is off")
    user.add_argument("--user", required=True)
    user.add_argument("--role", choices=[role.value for role in Role], default=Role.READER.value)
    token = commands.add_parser("token", help="create a login token for a user of the API")
    token.add_argument("--client", required=True)
    token.add_argument("--user", required=True)
    return parser


def find_files(paths: list[Path]) -> dict[str, Path]:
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
