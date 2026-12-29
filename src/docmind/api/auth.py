"""Signed login tokens (JWT). A token is the only place the API learns who is asking.

It names the user. Whether they may still log in, and their role, is looked up each time.
"""

from datetime import UTC, datetime, timedelta

import jwt
from pydantic import BaseModel, ConfigDict

from docmind.accounts import Accounts, open_accounts
from docmind.config import Settings
from docmind.domain import Name, Role
from docmind.errors import AuthError, ConfigError, UnknownAccountError

_ALGORITHM = "HS256"
_MIN_SECRET_CHARS = 32


class Identity(BaseModel):
    model_config = ConfigDict(frozen=True)

    client: Name
    user: Name
    role: Role


class TokenAuth:
    def __init__(self, secret: str, lifetime: timedelta, accounts: Accounts) -> None:
        if len(secret) < _MIN_SECRET_CHARS:
            raise ConfigError(f"DOCMIND_AUTH_SECRET needs at least {_MIN_SECRET_CHARS} characters")
        self._secret = secret
        self._lifetime = lifetime
        self._accounts = accounts

    def create(self, client: str, user: str) -> str:
        login = self._accounts.find_login(client, user)
        if login is None:
            raise UnknownAccountError("there is no such user, or they are turned off")
        claims = {
            "client": client,
            "sub": user,
            "version": login.token_version,
            "exp": datetime.now(UTC) + self._lifetime,
        }
        return jwt.encode(claims, self._secret, algorithm=_ALGORITHM)

    def verify(self, token: str) -> Identity:
        """Raises AuthError unless the token is ours, not expired and not cancelled."""
        try:
            claims = jwt.decode(
                token,
                self._secret,
                # Fixed here, so a token cannot choose a weaker algorithm or none.
                algorithms=[_ALGORITHM],
                options={"require": ["exp", "sub", "client", "version"]},
            )
        except jwt.InvalidTokenError as err:
            raise AuthError("the token is not valid") from err
        client, user = claims["client"], claims["sub"]
        login = self._accounts.find_login(client, user)
        if login is None or login.token_version != claims["version"]:
            raise AuthError("the token is no longer valid")
        return Identity(client=client, user=user, role=login.role)


def load_auth(settings: Settings, accounts: Accounts | None = None) -> TokenAuth:
    if settings.auth_secret is None:
        raise ConfigError(
            "set DOCMIND_AUTH_SECRET in .env (create one with `openssl rand -hex 32`)"
        )
    return TokenAuth(
        settings.auth_secret.get_secret_value(),
        timedelta(hours=settings.token_hours),
        accounts or open_accounts(settings),
    )
