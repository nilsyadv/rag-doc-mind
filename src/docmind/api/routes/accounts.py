"""Clients, their users and login tokens. Admins only."""

from typing import Annotated

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, Field

from docmind.accounts import AccountName, Client, User
from docmind.api.deps import ServicesDep, only_admins
from docmind.domain import Role

router = APIRouter(prefix="/admin/clients", tags=["accounts"], dependencies=[Depends(only_admins)])


class NewClient(BaseModel):
    name: AccountName


class ClientChange(BaseModel):
    active: bool


class NewUser(BaseModel):
    name: AccountName
    role: Role


class UserChange(BaseModel):
    # Leave out what should stay as it is.
    role: Role | None = None
    active: bool | None = None


class Token(BaseModel):
    token: str


Limit = Annotated[int, Field(ge=1, le=1_000_000)]


class LimitsChange(BaseModel):
    # Leave out what should stay as it is. Null goes back to the default.
    questions_per_minute: Limit | None = None
    questions_per_day: Limit | None = None
    documents: Limit | None = None


class Usage(BaseModel):
    limit: int
    used: int


class ClientUsage(BaseModel):
    questions_per_minute: Usage
    # In the last 24 hours.
    questions_per_day: Usage
    documents: Usage


@router.get("")
def list_clients(services: ServicesDep) -> list[Client]:
    return services.accounts.clients()


@router.post("", status_code=status.HTTP_204_NO_CONTENT)
def add_client(body: NewClient, services: ServicesDep) -> None:
    services.accounts.add_client(body.name)


@router.patch("/{client}", status_code=status.HTTP_204_NO_CONTENT)
def change_client(client: str, body: ClientChange, services: ServicesDep) -> None:
    """Turning a client off stops all its users at once. Its documents stay."""
    services.accounts.set_client_active(client, body.active)


@router.get("/{client}/users")
def list_users(client: str, services: ServicesDep) -> list[User]:
    return services.accounts.users(client)


@router.post("/{client}/users", status_code=status.HTTP_204_NO_CONTENT)
def add_user(client: str, body: NewUser, services: ServicesDep) -> None:
    services.accounts.add_user(client, body.name, body.role)


@router.patch("/{client}/users/{user}", status_code=status.HTTP_204_NO_CONTENT)
def change_user(client: str, user: str, body: UserChange, services: ServicesDep) -> None:
    """Works at once, also for tokens the user has. Turning a user off cancels their tokens."""
    services.accounts.change_user(client, user, body.role, body.active)


@router.post("/{client}/users/{user}/tokens")
def create_token(client: str, user: str, services: ServicesDep) -> Token:
    return Token(token=services.auth.create(client, user))


@router.delete("/{client}/users/{user}/tokens", status_code=status.HTTP_204_NO_CONTENT)
def cancel_tokens(client: str, user: str, services: ServicesDep) -> None:
    """Every token of the user stops working. They can get a new one."""
    services.accounts.cancel_tokens(client, user)


@router.get("/{client}/limits")
def show_limits(client: str, services: ServicesDep) -> ClientUsage:
    limits = services.accounts.limits(client)
    minute, day = services.accounts.questions_asked(client)
    return ClientUsage(
        questions_per_minute=Usage(limit=limits.questions_per_minute, used=minute),
        questions_per_day=Usage(limit=limits.questions_per_day, used=day),
        documents=Usage(limit=limits.documents, used=services.store.count_documents(client)),
    )


@router.patch("/{client}/limits", status_code=status.HTTP_204_NO_CONTENT)
def change_limits(client: str, body: LimitsChange, services: ServicesDep) -> None:
    """Works at once. A client with more documents than its new limit keeps them."""
    services.accounts.change_limits(client, body.model_dump(exclude_unset=True))
