"""Actions on the data of every client. Admins only."""

from typing import Annotated

from fastapi import APIRouter, Query

from docmind.api.deps import Admin, ServicesDep, check_confirmed
from docmind.api.routes.documents import Cleared

router = APIRouter(prefix="/admin", tags=["admin"])

_ALL_CLIENTS = "all clients"


@router.delete("/documents", name="delete documents of every client")
def clear_every_client(
    _identity: Admin,
    services: ServicesDep,
    confirm: Annotated[str, Query(description=f"Write `{_ALL_CLIENTS}`.")],
) -> Cleared:
    """Delete every document of every client. This cannot be undone."""
    check_confirmed(confirm, _ALL_CLIENTS)
    return Cleared(deleted_passages=services.pipeline.clear_every_client())
