"""Typed settings, read from DOCMIND_* environment variables and .env."""

import re
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from docmind.errors import ConfigError

# Embedding models add a start and an end marker to every text.
_MARKER_TOKENS = 2

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]
LlmProvider = Literal["claude", "gemini", "grok", "deepseek", "groq", "ollama"]

_DEFAULT_CLAUDE_MODEL = "claude-opus-5-6"
# Ollama runs on our own machine and needs no key.
_KEY_FIELDS: dict[LlmProvider, str] = {
    "claude": "anthropic_api_key",
    "gemini": "google_api_key",
    "grok": "xai_api_key",
    "deepseek": "deepseek_api_key",
    "groq": "groq_api_key",
}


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

    # The answer model. Changing it needs no re-indexing.
    llm_provider: LlmProvider = "claude"
    # Only Claude has a default. Other providers need a model name.
    llm_model: str | None = None
    # Tried once when the main model is busy. Same provider and key, so no other company
    # receives document text.
    llm_backup_model: str | None = None
    # For each of at most two tries.
    llm_timeout_s: int = Field(default=30, ge=5)

    # Answers kept in memory by the API for repeated questions. 0 turns this off.
    answer_cache_size: int = Field(default=1000, ge=0)
    answer_cache_hours: int = Field(default=24, ge=1)

    # Only used with the ollama provider. Document text is sent to this address.
    ollama_url: str = "http://localhost:11434"

    # Unprefixed because these are the names the providers' own tools already use.
    anthropic_api_key: SecretStr | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")
    google_api_key: SecretStr | None = Field(default=None, validation_alias="GOOGLE_API_KEY")
    xai_api_key: SecretStr | None = Field(default=None, validation_alias="XAI_API_KEY")
    deepseek_api_key: SecretStr | None = Field(default=None, validation_alias="DEEPSEEK_API_KEY")
    # Groq hosts open models. It is not xAI, which makes Grok.
    groq_api_key: SecretStr | None = Field(default=None, validation_alias="GROQ_API_KEY")

    # Only for questions to the web, which are sent to Tavily.
    tavily_api_key: SecretStr | None = Field(default=None, validation_alias="TAVILY_API_KEY")

    # Signs the API's login tokens. Changing it cancels every token.
    auth_secret: SecretStr | None = None
    token_hours: int = Field(default=8, ge=1)
    max_upload_mb: int = Field(default=50, ge=1)

    # For each client of the API, unless an admin gives it other ones. A day is the last 24 hours.
    questions_per_minute: int = Field(default=10, ge=1)
    questions_per_day: int = Field(default=200, ge=1)
    max_documents: int = Field(default=100, ge=1)
    # How long to keep the record of who did what.
    record_days: int = Field(default=90, ge=1)

    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = "docmind"

    # Changing either model means re-indexing every document.
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    embedding_max_tokens: int = Field(default=512, ge=1)

    # In the embedding model's tokens. The answer model does not affect these.
    chunk_size: int = Field(default=400, ge=50)
    chunk_overlap_percent: int = Field(default=20, ge=0, le=50)

    # Candidates fetched from search, then how many survive reranking.
    retrieve_k: int = Field(default=20, ge=1)
    final_k: int = Field(default=5, ge=1)

    # Can be changed without re-indexing, but min_relevance must then be set again.
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    # Off by default. The model orders chunks well, but scores a right one worded differently
    # from the question almost as low as a wrong one, so a cut-off hides answers. In tests even
    # 0.00002 did, and it never left out every chunk when there was no answer.
    min_relevance: float = Field(default=0, ge=0, le=1)

    @property
    def llm_model_name(self) -> str | None:
        default = _DEFAULT_CLAUDE_MODEL if self.llm_provider == "claude" else None
        return self.llm_model or default

    @property
    def llm_api_key(self) -> SecretStr | None:
        field = _KEY_FIELDS.get(self.llm_provider)
        key: SecretStr | None = getattr(self, field) if field else None
        return key

    @property
    def missing_llm_key(self) -> str | None:
        """The variable that must still be set to use the provider."""
        field = _KEY_FIELDS.get(self.llm_provider)
        return field.upper() if field and self.llm_api_key is None else None

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def collection_name(self) -> str:
        """One collection per pair of models, because their vectors must never be mixed."""
        parts = (self.qdrant_collection, self.embedding_model, self.sparse_model)
        return "--".join(re.sub(r"[^a-z0-9]+", "-", part.lower()).strip("-") for part in parts)

    @property
    def heading_room(self) -> int:
        """Tokens left beside a full chunk before the embedding model cuts text off."""
        return self.embedding_max_tokens - _MARKER_TOKENS - self.chunk_size

    @model_validator(mode="after")
    def _check_related_values(self) -> Self:
        if self.heading_room < 0:
            raise ValueError("chunk_size does not fit embedding_max_tokens")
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
