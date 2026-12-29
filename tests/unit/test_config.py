from pathlib import Path

import pytest

from docmind.config import get_settings
from docmind.errors import ConfigError

REPO_ROOT = Path(__file__).parents[2]


def test_defaults_match_documented_pipeline() -> None:
    settings = get_settings()
    assert (settings.chunk_size, settings.chunk_overlap_percent) == (400, 20)
    assert (settings.retrieve_k, settings.final_k) == (20, 5)
    # A cut-off hid right answers in tests.
    assert settings.min_relevance == 0
    assert settings.anthropic_api_key is None


def test_derived_values_follow_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCMIND_DATA_DIR", "elsewhere")
    monkeypatch.setenv("DOCMIND_CHUNK_SIZE", "500")
    settings = get_settings()
    assert settings.models_dir == Path("elsewhere/models")
    assert settings.heading_room == 10


def test_each_model_gets_its_own_collection(monkeypatch: pytest.MonkeyPatch) -> None:
    default = get_settings().collection_name
    assert default == "docmind--baai-bge-small-en-v1-5--qdrant-bm25"
    get_settings.cache_clear()
    monkeypatch.setenv("DOCMIND_EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
    assert get_settings().collection_name != default


def test_environment_overrides_env_file(monkeypatch: pytest.MonkeyPatch) -> None:
    Path(".env").write_text("DOCMIND_CHUNK_SIZE=300\nDOCMIND_FINAL_K=3\n")
    monkeypatch.setenv("DOCMIND_CHUNK_SIZE", "350")
    settings = get_settings()
    assert settings.chunk_size == 350
    assert settings.final_k == 3


def test_env_example_loads_and_blank_secrets_are_unset() -> None:
    Path(".env").write_text((REPO_ROOT / ".env.example").read_text())
    settings = get_settings()
    assert settings.anthropic_api_key is None
    assert settings.qdrant_api_key is None


def test_api_key_is_read_but_never_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key")
    settings = get_settings()
    assert settings.anthropic_api_key is not None
    assert settings.anthropic_api_key.get_secret_value() == "fake-key"
    assert "fake-key" not in repr(settings)


@pytest.mark.parametrize(
    ("variables", "message"),
    [
        ({"DOCMIND_CHUNK_SIZE": "511"}, "embedding_max_tokens"),
        ({"DOCMIND_CHUNK_OVERLAP_PERCENT": "51"}, "chunk_overlap_percent"),
        ({"DOCMIND_RETRIEVE_K": "4", "DOCMIND_FINAL_K": "5"}, "final_k"),
        ({"DOCMIND_CHUNK_SIZE": "49"}, "chunk_size"),
        ({"DOCMIND_RETRIEVE_K": "many"}, "retrieve_k"),
        ({"DOCMIND_LOG_LEVEL": "LOUD"}, "log_level"),
    ],
)
def test_invalid_values_raise_config_error(
    monkeypatch: pytest.MonkeyPatch, variables: dict[str, str], message: str
) -> None:
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ConfigError, match=message):
        get_settings()


def test_config_error_does_not_leak_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key")
    monkeypatch.setenv("DOCMIND_FINAL_K", "50")
    with pytest.raises(ConfigError) as caught:
        get_settings()
    assert "fake-key" not in str(caught.value)
