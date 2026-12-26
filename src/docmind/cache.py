"""Remembers recent answers, so a repeated question does not call the answer model again."""

import hashlib
import json
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from threading import Lock

from langchain_core.documents import Document

from docmind.domain import Answer
from docmind.generation.context import build_messages


class AnswerCache:
    """In memory only, so answers are never written to disk. Safe to use from many threads."""

    def __init__(
        self, size: int, lifetime_s: float, now: Callable[[], float] = time.monotonic
    ) -> None:
        self._size = size
        self._lifetime_s = lifetime_s
        self._now = now
        self._lock = Lock()
        # Key to expiry time and answer, least recently used first.
        self._answers: OrderedDict[str, tuple[float, Answer]] = OrderedDict()

    def get(self, key: str) -> Answer | None:
        with self._lock:
            expires, answer = self._answers.get(key, (0.0, None))
            if answer is None:
                return None
            if self._now() >= expires:
                del self._answers[key]
                return None
            self._answers.move_to_end(key)
            return answer

    def put(self, key: str, answer: Answer) -> None:
        with self._lock:
            self._answers[key] = (self._now() + self._lifetime_s, answer)
            self._answers.move_to_end(key)
            if len(self._answers) > self._size:
                self._answers.popitem(last=False)


def cache_key(question: str, chunks: Sequence[Document]) -> str:
    """Covers everything the answer depends on.

    The chunks come from a search made with the user's current access. So a changed document or
    lost access gives another key, and users share an answer only if they may read all of it.
    """
    same_words = " ".join(question.casefold().split())
    sent = [message.content for message in build_messages(same_words, chunks)]
    sources = [chunk.metadata["source"] for chunk in chunks]
    return hashlib.sha256(json.dumps([sent, sources]).encode()).hexdigest()
