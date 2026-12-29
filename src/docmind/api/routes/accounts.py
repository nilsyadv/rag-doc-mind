"""Clients, their users and login tokens. Admins only."""

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel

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
