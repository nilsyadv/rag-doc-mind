import os
from collections.abc import Iterator
from pathlib import Path

import pytest
import structlog

from docmind.config import get_settings


@pytest.fixture(autouse=True)
def isolated_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Keep the developer's real .env, variables and logging setup out of tests."""
    for name in list(os.environ):
        if name.upper().startswith("DOCMIND_") or name.upper() == "ANTHROPIC_API_KEY":
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
    structlog.reset_defaults()
    structlog.contextvars.clear_contextvars()
