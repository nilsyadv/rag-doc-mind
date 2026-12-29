"""Does the answer model choose the right database query? Run it with `make eval-database`."""

import json
import sys
import time
from datetime import date
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from typing import Any

from docmind.config import get_settings
from docmind.database.ask import DataAnswer, DataService, load_data_service
from docmind.errors import DocMindError, GenerationError
from docmind.logging import configure_logging

QUESTIONS = Path(__file__).parent / "datasets" / "database_qa.jsonl"
# Fixed, so that "last month" always has the same answer.
TODAY = date(2026, 12, 30)

RIGHT, WRONG, MISSED, NO_REPLY = (
    "right",
    "WRONG ANSWER SHOWN",
    "not found, but should be",
    "no reply",
)


def load_questions() -> list[dict[str, Any]]:
    return [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines()]


def judge(service: DataService, asked: dict[str, Any], answer: DataAnswer) -> str:
    """Compares what is shown with what the right query gives."""
    if asked["query"] is None:
        return WRONG if answer.found else RIGHT
    if not answer.found:
        return MISSED
    right = service.run(asked["query"], asked["values"], asked["client"])
    return RIGHT if (answer.text, answer.rows) == (right.text, right.rows) else WRONG


def main() -> int:
    configure_logging("ERROR")
    counts: dict[str, int] = {}
    seconds = []
    with TemporaryDirectory(prefix="docmind-") as folder:
        # A new sample database, so that an old one cannot change the scores.
        settings = get_settings().model_copy(update={"data_dir": Path(folder)})
        try:
            service = load_data_service(settings, today=lambda: TODAY)
            for number, asked in enumerate(load_questions(), start=1):
                started = time.perf_counter()
                chosen = ""
                try:
                    answer = service.ask(asked["question"], asked["client"])
                    verdict = judge(service, asked, answer)
                    chosen = f"{answer.query} {answer.values}" if answer.found else "not found"
                except GenerationError as err:
                    if number == 1:
                        raise
                    verdict, chosen = NO_REPLY, str(err)
                seconds.append(time.perf_counter() - started)
                counts[verdict] = counts.get(verdict, 0) + 1
                print(f"{number:>2} {verdict:<25} {asked['question']}  ->  {chosen}", flush=True)
        except DocMindError as err:
            print(f"error: {err}", file=sys.stderr)
            return 1
    print(f"\n{settings.llm_provider} {settings.llm_model_name}, median {median(seconds):.1f} s")
    for verdict in (RIGHT, WRONG, MISSED, NO_REPLY):
        print(f"{verdict:<25} {counts.get(verdict, 0)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
