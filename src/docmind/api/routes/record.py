"""Who did what. Admins only, and nobody can change it here."""

from typing import Annotated

from fastapi import APIRouter, Query
from pydantic import AwareDatetime, BaseModel

from docmind.accounts import RecordedAction
from docmind.api.deps import Admin, ServicesDep

router = APIRouter(prefix="/admin/record", tags=["accounts"])

_PAGE_SIZE = 100


class RecordPage(BaseModel):
    actions: list[RecordedAction]
    # Send this as `before` to get the next page. Null on the last page.
    next: int | None


@router.get("")
def show_record(
    _identity: Admin,
    services: ServicesDep,
    client: Annotated[str | None, Query(description="Whose user did it.")] = None,
    user: str | None = None,
    action: Annotated[str | None, Query(description="Such as `delete document`.")] = None,
    since: AwareDatetime | None = None,
    until: AwareDatetime | None = None,
    before: Annotated[int | None, Query(description="`next` of the page before.")] = None,
) -> RecordPage:
    """Newest first. An action without a `status` was never finished."""
    found = services.accounts.recorded(_PAGE_SIZE + 1, client, user, action, since, until, before)
    page = found[:_PAGE_SIZE]
    return RecordPage(actions=page, next=page[-1].id if len(found) > _PAGE_SIZE else None)
