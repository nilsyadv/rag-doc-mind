"""Answers a question from the chunks found, if they support the answer."""

import time
from collections.abc import Callable, Sequence

from langchain_core.documents import Document

from docmind.cache import AnswerCache, cache_key
from docmind.config import Settings
from docmind.domain import NOT_FOUND, Answer, ModelAnswer
from docmind.generation.citations import check_answer
from docmind.generation.context import build_messages
from docmind.generation.model import ModelCaller, StructuredModel, load_models
from docmind.logging import get_logger, step

log = get_logger(__name__)


class Generator:
    def __init__(
        self,
        model: StructuredModel,
        backup: StructuredModel | None = None,
        cache: AnswerCache | None = None,
        pause: Callable[[float], None] = time.sleep,
    ) -> None:
        self._caller = ModelCaller(ModelAnswer, model, backup, pause)
        self._cache = cache

    def answer(self, question: str, chunks: Sequence[Document]) -> Answer:
        if not chunks:
            return NOT_FOUND
        key = cache_key(question, chunks)
        if self._cache and (saved := self._cache.get(key)):
            log.info("question_answered", answered_by="cache", found=saved.found)
            return saved

        with step("model"):
            reply = self._caller.ask(build_messages(question, chunks))
        with step("check") as result:
            answer = check_answer(reply.parsed, chunks, question)
            result["found"] = answer.found
        log.info(
            "question_answered",
            answered_by=reply.answered_by,
            found=answer.found,
            model_found=reply.parsed.found,
            citations=len(answer.citations),
            input_tokens=reply.input_tokens,
            output_tokens=reply.output_tokens,
        )
        # A backup's answer is not kept, so the main model answers once it is free again.
        if self._cache and reply.answered_by == "main":
            self._cache.put(key, answer)
        return answer


def load_generator(settings: Settings) -> Generator:
    model, backup = load_models(settings, ModelAnswer, settings.llm_timeout_s)
    size, lifetime_s = settings.answer_cache_size, settings.answer_cache_hours * 3600
    return Generator(model, backup, AnswerCache(size, lifetime_s) if size else None)
