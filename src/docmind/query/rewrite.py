"""Turns a follow-up, such as "And in Italy?", into a question that can be searched alone."""

import time
from collections.abc import Callable, Sequence
from html import escape
from importlib.resources import files

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from docmind.config import Settings
from docmind.domain import Turn
from docmind.errors import GenerationError
from docmind.generation.model import ModelCaller, StructuredModel, load_models
from docmind.logging import get_logger, step
from docmind.safety.injection import clean_links, clean_text

log = get_logger(__name__)

MAX_TURNS = 3
_MAX_ANSWER_CHARS = 2000
_MAX_QUESTION_CHARS = 2000
# For each of two tries. Shorter than for answers, because the user waits for both.
_TIMEOUT_S = 10


# What the model returns. Not a docstring, because LangChain would send that to the model.
class StandaloneQuestion(BaseModel):
    question: str


class Rewriter:
    def __init__(
        self,
        model: StructuredModel,
        backup: StructuredModel | None = None,
        pause: Callable[[float], None] = time.sleep,
    ) -> None:
        self._caller = ModelCaller(StandaloneQuestion, model, backup, pause)

    def rewrite(self, question: str, history: Sequence[Turn]) -> str:
        """Raises GenerationError rather than guess, which could answer another question."""
        if not history:
            return question
        turns = history[-MAX_TURNS:]
        with step("rewrite"):
            reply = self._caller.ask(_build_messages(question, turns))
        # Apps show this question, so it gets the same care as an answer.
        said = [question, *(text for turn in turns for text in (turn.question, turn.answer))]
        full = clean_links(clean_text(reply.parsed.question), said).strip()
        if not full or len(full) > _MAX_QUESTION_CHARS:
            raise GenerationError("the answer model gave no usable question")
        log.info(
            "question_rewritten",
            answered_by=reply.answered_by,
            changed=full != question,
            input_tokens=reply.input_tokens,
            output_tokens=reply.output_tokens,
        )
        return full


def _build_messages(question: str, history: Sequence[Turn]) -> list[BaseMessage]:
    rules = files("docmind.prompts").joinpath("rewrite.md").read_text(encoding="utf-8")
    turns = "\n".join(_turn(turn) for turn in history)
    asked = _escape(question)
    text = f"<conversation>\n{turns}\n</conversation>\n\nLatest question: {asked}"
    return [SystemMessage(rules), HumanMessage(text)]


def _turn(turn: Turn) -> str:
    answered = _escape(turn.answer[:_MAX_ANSWER_CHARS]) or "(not found)"
    return f"<question>{_escape(turn.question)}</question>\n<answer>{answered}</answer>"


def _escape(text: str) -> str:
    """So text cannot close its tag, for example an answer that quotes a document."""
    return escape(clean_text(text), quote=False)


def load_rewriter(settings: Settings) -> Rewriter:
    return Rewriter(*load_models(settings, StandaloneQuestion, _TIMEOUT_S))
