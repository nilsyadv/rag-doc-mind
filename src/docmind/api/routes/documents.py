"""Listing documents for everyone, and adding and removing them for editors."""

import shutil
from datetime import datetime
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Form, HTTPException, Query, UploadFile, status
from pydantic import BaseModel, StringConstraints

from docmind.api.deps import Editor, LoggedIn, RecordDep, ServicesDep, check_confirmed
from docmind.domain import Access, DocumentInfo, Name, Role, SearchFilter, Users
from docmind.ingestion.pipeline import Outcome

router = APIRouter(prefix="/documents", tags=["documents"])

_MAX_NAME_CHARS = 200
_PAGE_SIZE = 100
SourceName = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=_MAX_NAME_CHARS)
]


class SavedDocument(BaseModel):
    # The name used in citations, and to delete it.
    source: str
    status: Outcome


class ListedDocument(BaseModel):
    source: str
    doc_type: str | None
    tags: tuple[str, ...]
    uploaded_at: datetime
    # A document is stored as one or more passages.
    passages: int
    # Who may read it, or null for everyone in the client. Readers do not get this field.
    users: tuple[str, ...] | None = None


class DocumentPage(BaseModel):
    documents: list[ListedDocument]
    # Send this as `after` to get the next page. Null on the last page.
    next: UUID | None


class Cleared(BaseModel):
    # A document is stored as one or more passages.
    deleted_passages: int


class TextDocument(BaseModel):
    name: SourceName
    text: str
    # Leave out to let everyone in the client read it.
    users: Users | None = None
    doc_type: Name | None = None
    tags: tuple[Name, ...] = ()


# Without the fields that were not set, so that readers do not see `users`.
@router.get("", response_model_exclude_unset=True)
def list_documents(
    identity: LoggedIn,
    services: ServicesDep,
    doc_type: Name | None = None,
    tags: Annotated[list[Name] | None, Query(description="Has at least one of these.")] = None,
    after: Annotated[UUID | None, Query(description="`next` of the page before.")] = None,
) -> DocumentPage:
    """Readers get the documents they may read. Others get all of the client's documents."""
    where = SearchFilter(doc_type=doc_type, tags=tuple(tags or ()))
    start = str(after) if after else None
    is_reader = identity.role is Role.READER
    if is_reader:
        access = Access(client=identity.client, user=identity.user)
        found, following = services.store.list_readable(access, where, _PAGE_SIZE, start)
    else:
        found, following = services.store.list_client(identity.client, where, _PAGE_SIZE, start)
    documents = []
    for document in sorted(found, key=lambda document: document.source):
        listed = ListedDocument(**document.model_dump(exclude={"allowed_users"}))
        if not is_reader:
            listed.users = document.allowed_users
        documents.append(listed)
    return DocumentPage(documents=documents, next=UUID(following) if following else None)


@router.post("", name="add document")
def upload(
    file: UploadFile,
    identity: Editor,
    services: ServicesDep,
    line: RecordDep,
    users: Annotated[
        list[Name] | None, Form(description="Leave out to let everyone in the client read it.")
    ] = None,
    doc_type: Annotated[Name | None, Form()] = None,
    tags: Annotated[list[Name] | None, Form()] = None,
) -> SavedDocument:
    name = _safe_name(file.filename or "")
    line.describe(name)
    info = DocumentInfo(
        client=identity.client,
        allowed_users=tuple(users) if users else None,
        doc_type=doc_type,
        tags=tuple(tags or ()),
    )
    most = services.accounts.limits(identity.client).documents
    with TemporaryDirectory(prefix="docmind-") as folder:
        path = Path(folder) / name
        with path.open("wb") as copy:
            shutil.copyfileobj(file.file, copy)
        return SavedDocument(
            source=name, status=services.pipeline.ingest_file(path, info, max_documents=most)
        )


@router.post("/text", name="add document")
def save_text(
    body: TextDocument, identity: Editor, services: ServicesDep, line: RecordDep
) -> SavedDocument:
    line.describe(body.name)
    info = DocumentInfo(
        client=identity.client, allowed_users=body.users, doc_type=body.doc_type, tags=body.tags
    )
    most = services.accounts.limits(identity.client).documents
    outcome = services.pipeline.ingest_text(body.text, body.name, info, most)
    return SavedDocument(source=body.name, status=outcome)


@router.delete("", name="delete all documents")
def clear(
    identity: Editor,
    services: ServicesDep,
    confirm: Annotated[str, Query(description="Write the client's name.")],
) -> Cleared:
    """Delete every document of the client, private ones included. This cannot be undone."""
    check_confirmed(confirm, identity.client)
    return Cleared(deleted_passages=services.pipeline.clear_client(identity.client))


# `path` because documents saved from a folder have names like 2025/report.pdf.
@router.delete("/{source:path}", name="delete document", status_code=status.HTTP_204_NO_CONTENT)
def delete(source: str, identity: Editor, services: ServicesDep) -> None:
    """Succeeds even if there is no such document."""
    services.store.delete(identity.client, source)


def _safe_name(filename: str) -> str:
    """The bare file name. It comes from the caller and is used to write a temporary file."""
    name = PurePosixPath(filename.replace("\\", "/")).name.strip()
    too_long = len(name.encode()) > _MAX_NAME_CHARS
    if not name or name.startswith(".") or too_long or not name.isprintable():
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "the file name is not usable")
    return name
