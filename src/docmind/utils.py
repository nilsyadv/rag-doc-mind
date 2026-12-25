"""Small helpers shared by more than one stage."""

import hashlib
import time
from collections.abc import Callable
from pathlib import Path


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
