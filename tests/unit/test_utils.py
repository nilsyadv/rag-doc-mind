import hashlib
from pathlib import Path

import pytest

from docmind.utils import Stopwatch, sha256_file


@pytest.mark.parametrize("content", [b"", b"docmind", b"x" * 1_000_000])
def test_sha256_matches_content(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "file.bin"
    path.write_bytes(content)
    assert sha256_file(path) == hashlib.sha256(content).hexdigest()


def test_sha256_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        sha256_file(tmp_path / "missing.pdf")


def test_stopwatch_reports_milliseconds_since_creation() -> None:
    ticks = iter([10.0, 10.25, 11.5])
    watch = Stopwatch(clock=lambda: next(ticks))
    assert watch.elapsed_ms() == 250
    assert watch.elapsed_ms() == 1500
