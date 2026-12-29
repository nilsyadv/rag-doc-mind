"""Signed login tokens (JWT). A token is the only place the API learns who is asking."""

from datetime import UTC, datetime, timedelta
from enum import StrEnum

import jwt
from pydantic import BaseModel, ConfigDict, ValidationError

from docmind.config import Settings
from docmind.domain import Name
from docmind.errors import AuthError, ConfigError

_ALGORITHM = "HS256"
_MIN_SECRET_CHARS = 32


class Role(StrEnum):
    READER = "reader"
    # Can also add, replace and delete any document of the client.
    EDITOR = "editor"
    # Can ask, and delete the documents of every client. For whoever runs DocMind.
    ADMIN = "admin"


class Identity(BaseModel):
    model_config = ConfigDict(frozen=True)

    client: Name
    user: Name
    role: Role


class TokenAuth:
    def __init__(self, secret: str, lifetime: timedelta) -> None:
        if len(secret) < _MIN_SECRET_CHARS:
            raise ConfigError(f"DOCMIND_AUTH_SECRET needs at least {_MIN_SECRET_CHARS} characters")
        self._secret = secret
        self._lifetime = lifetime

    def create(self, identity: Identity) -> str:
        claims = {
            "client": identity.client,
            "sub": identity.user,
            "role": identity.role.value,
            "exp": datetime.now(UTC) + self._lifetime,
        }
        return jwt.encode(claims, self._secret, algorithm=_ALGORITHM)

    def verify(self, token: str) -> Identity:
        """Raises AuthError unless the token is ours, complete and not expired."""
        try:
            claims = jwt.decode(
                token,
                self._secret,
                # Fixed here, so a token cannot choose a weaker algorithm or none.
                algorithms=[_ALGORITHM],
                options={"require": ["exp", "sub"]},
            )
            return Identity.model_validate(
                {"client": claims.get("client"), "user": claims["sub"], "role": claims.get("role")}
            )
        except (jwt.InvalidTokenError, ValidationError) as err:
            raise AuthError("the token is not valid") from err


def load_auth(settings: Settings) -> TokenAuth:
    if settings.auth_secret is None:
        raise ConfigError(
            "set DOCMIND_AUTH_SECRET in .env (create one with `openssl rand -hex 32`)"
        )
    return TokenAuth(settings.auth_secret.get_secret_value(), timedelta(hours=settings.token_hours))
