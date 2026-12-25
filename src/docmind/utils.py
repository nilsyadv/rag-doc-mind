"""Small helpers shared by more than one stage."""

import hashlib
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    """Hash a file's content without loading it all into memory."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class Stopwatch:
    """Measures elapsed time from creation. The clock is injectable for tests."""

    def __init__(self, clock: Callable[[], float] = time.perf_counter) -> None:
        self._clock = clock
        self._started = clock()

    def elapsed_ms(self) -> int:
        return round((self._clock() - self._started) * 1000)


def place_of(metadata: Mapping[str, Any]) -> str:
    """Where a chunk is, for people to find it, such as `report.pdf, pages 2-3`."""
    source, heading = metadata["source"], metadata.get("heading")
    first, last = metadata.get("page_start"), metadata.get("page_end")
    if first is not None:
        return f"{source}, page {first}" if first == last else f"{source}, pages {first}-{last}"
    return f"{source}, {heading}" if heading else str(source)
