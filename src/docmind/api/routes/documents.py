"""Adding and removing documents. Editors only."""

import shutil
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Annotated

from fastapi import APIRouter, Form, HTTPException, Query, UploadFile, status
from pydantic import BaseModel, StringConstraints

from docmind.api.deps import Editor, ServicesDep, check_confirmed
from docmind.domain import DocumentInfo, Name, Users
from docmind.ingestion.pipeline import Outcome

router = APIRouter(prefix="/documents", tags=["documents"])

_MAX_NAME_CHARS = 200
SourceName = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=_MAX_NAME_CHARS)
]


class SavedDocument(BaseModel):
    # The name used in citations, and to delete it.
    source: str
    status: Outcome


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


@router.post("")
def upload(
    file: UploadFile,
    identity: Editor,
    services: ServicesDep,
    users: Annotated[
        list[Name] | None, Form(description="Leave out to let everyone in the client read it.")
    ] = None,
    doc_type: Annotated[Name | None, Form()] = None,
    tags: Annotated[list[Name] | None, Form()] = None,
) -> SavedDocument:
    name = _safe_name(file.filename or "")
    info = DocumentInfo(
        client=identity.client,
        allowed_users=tuple(users) if users else None,
        doc_type=doc_type,
        tags=tuple(tags or ()),
    )
    with TemporaryDirectory(prefix="docmind-") as folder:
        path = Path(folder) / name
        with path.open("wb") as copy:
            shutil.copyfileobj(file.file, copy)
        return SavedDocument(source=name, status=services.pipeline.ingest_file(path, info))


@router.post("/text")
def save_text(body: TextDocument, identity: Editor, services: ServicesDep) -> SavedDocument:
    info = DocumentInfo(
        client=identity.client, allowed_users=body.users, doc_type=body.doc_type, tags=body.tags
    )
    outcome = services.pipeline.ingest_text(body.text, body.name, info)
    return SavedDocument(source=body.name, status=outcome)


@router.delete("")
def clear(
    identity: Editor,
    services: ServicesDep,
    confirm: Annotated[str, Query(description="Write the client's name.")],
) -> Cleared:
    """Delete every document of the client, private ones included. This cannot be undone."""
    check_confirmed(confirm, identity.client)
    return Cleared(deleted_passages=services.pipeline.clear_client(identity.client))


# `path` because documents saved from a folder have names like 2025/report.pdf.
@router.delete("/{source:path}", status_code=status.HTTP_204_NO_CONTENT)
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
