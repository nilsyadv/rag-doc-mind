"""Typed settings, read from DOCMIND_* environment variables and .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from docmind.errors import ConfigError

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DOCMIND_",
        env_file=".env",
        # A blank line copied from .env.example means "not set", not an empty secret.
        env_ignore_empty=True,
        extra="ignore",
        frozen=True,
        # Validation errors would otherwise echo raw input, which may hold a key.
        hide_input_in_errors=True,
        populate_by_name=True,
    )

    log_level: LogLevel = "INFO"
    data_dir: Path = Path("data")

    # Unprefixed because it is the name the Anthropic SDK and tools already use.
    anthropic_api_key: SecretStr | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")

    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = "docmind"

    # Characters, not tokens.
    chunk_size: int = Field(default=1000, ge=100)
    chunk_overlap: int = Field(default=150, ge=0)

    # Candidates fetched from search, then how many survive reranking.
    retrieve_k: int = Field(default=20, ge=1)
    final_k: int = Field(default=5, ge=1)

    @model_validator(mode="after")
    def _check_related_values(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if self.final_k > self.retrieve_k:
            raise ValueError("final_k must not be larger than retrieve_k")
        return self


@lru_cache
def get_settings() -> Settings:
    """Load settings once per process."""
    try:
        return Settings()
    except ValidationError as err:
        raise ConfigError(f"invalid settings: {err}") from err
