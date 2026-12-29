"""Scores as DeepEval metrics. These compare exactly, so they need no judge model."""

import os
from typing import Any

# Before the import: no usage data is sent, and DeepEval does not read the keys in .env.
os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "1"
os.environ["DEEPEVAL_DISABLE_DOTENV"] = "1"

from deepeval.metrics import BaseMetric  # noqa: E402
from deepeval.test_case import LLMTestCase  # noqa: E402


class _Exact(BaseMetric):
    """1 or 0. What is compared was already worked out, and is in the test case's metadata."""

    threshold = 1.0
    async_mode = False

    def __init__(self, name: str) -> None:
        self._name = name

    def measure(self, test_case: LLMTestCase, *_: Any, **__: Any) -> float:
        self.score = float(test_case.metadata[self._name])
        self.success = self.score >= self.threshold
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *_: Any, **__: Any) -> float:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return bool(self.success)

    @property
    def __name__(self) -> str:
        return self._name


def test_case(row: dict[str, Any]) -> LLMTestCase:
    """One stored answer, in the form that DeepEval's metrics read."""
    from evals.ragbench import is_good

    return LLMTestCase(
        input=row["question"],
        actual_output=row["actual"] or "not found",
        expected_output=row["answer"],
        retrieval_context=[source["text"] for source in row["sources"]],
        metadata={
            "good result": is_good(row),
            "right document": row["document"] in {s["document"] for s in row["sources"]},
            "right citation": row["document"] in {c["source"] for c in row["citations"]},
        },
    )


def score(row: dict[str, Any]) -> dict[str, float]:
    case = test_case(row)
    metrics = [_Exact(name) for name in ("good result", "right document", "right citation")]
    return {metric.__name__: metric.measure(case) for metric in metrics}
