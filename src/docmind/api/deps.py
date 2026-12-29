"""What endpoints need: the loaded services, and who is asking."""

from dataclasses import dataclass
from typing import Annotated

import structlog
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from docmind.accounts import Accounts, RecordLine, open_accounts
from docmind.api.auth import Identity, TokenAuth, load_auth
from docmind.config import Settings
from docmind.domain import Role
from docmind.embeddings import load_embeddings
from docmind.errors import AuthError
from docmind.index import ChunkStore, open_store
from docmind.ingestion.pipeline import IngestPipeline, open_pipeline
from docmind.rag import RagService, build_service

# auto_error is off so that a missing token gets the same answer as a wrong one.
_bearer = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class Services:
    auth: TokenAuth
    accounts: Accounts
    store: ChunkStore
    pipeline: IngestPipeline
    rag: RagService
    max_upload_bytes: int


def load_services(settings: Settings) -> Services:
    # First, so a missing secret is reported before the slow models load.
    accounts = open_accounts(settings)
    auth = load_auth(settings, accounts)
    store = open_store(settings, *load_embeddings(settings))
    return Services(
        auth=auth,
        accounts=accounts,
        store=store,
        pipeline=open_pipeline(settings, store),
        rag=build_service(settings, store),
        max_upload_bytes=settings.max_upload_mb * 1024 * 1024,
    )


def _services(request: Request) -> Services:
    services: Services = request.app.state.services
    return services


ServicesDep = Annotated[Services, Depends(_services)]


def _logged_in(
    request: Request,
    services: ServicesDep,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> Identity:
    try:
        identity = services.auth.verify(credentials.credentials if credentials else "")
    except AuthError as err:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "a valid login token is needed",
            headers={"WWW-Authenticate": "Bearer"},
        ) from err
    # Here, so that no request that changes something can be forgotten, refused ones included.
    if request.method != "GET":
        request.state.record_line = services.accounts.start_action(
            identity.client,
            identity.user,
            identity.role,
            action=request.scope["route"].name,
            target="/".join(request.path_params.values()),
            track_id=structlog.contextvars.get_contextvars().get("track_id"),
        )
    return identity


LoggedIn = Annotated[Identity, Depends(_logged_in)]


def _record_line(request: Request, _identity: LoggedIn) -> RecordLine:
    line: RecordLine = request.state.record_line
    return line


# For what the address does not say. The result is added by `RequestLog` in app.py.
RecordDep = Annotated[RecordLine, Depends(_record_line)]


def _editor(identity: LoggedIn) -> Identity:
    if identity.role is not Role.EDITOR:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "only editors can change documents")
    return identity


Editor = Annotated[Identity, Depends(_editor)]


def only_admins(identity: LoggedIn) -> Identity:
    if identity.role is not Role.ADMIN:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "only admins can do this")
    return identity


Admin = Annotated[Identity, Depends(only_admins)]


def check_confirmed(given: str, expected: str) -> None:
    """For deleting many documents at once, which cannot be undone."""
    if given != expected:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            f"nothing was deleted, set confirm to: {expected}",
        )
