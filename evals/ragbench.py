"""Tests DocMind on T2-RAGBench: questions on real financial reports. Run it with `make ragbench`.

The questions come from the TAT-DQA part of https://huggingface.co/datasets/G4KMU/t2-ragbench
(CC BY 4.0). Every answer is stored with its sources, so that a judge can read them later and
another model's answers can be compared.
"""

import argparse
import json
import re
import sys
import time
from collections.abc import Callable, Sequence
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from statistics import median
from typing import Any, Literal

import httpx
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, ConfigDict
from structlog.testing import capture_logs

from docmind.config import Settings, get_settings
from docmind.domain import NOT_FOUND, Answer, ModelAnswer
from docmind.errors import DocMindError, GenerationError, ModelBusyError
from docmind.generation.generator import Generator
from docmind.generation.model import StructuredModel, load_models
from docmind.logging import configure_logging
from docmind.retrieval.retriever import open_retriever
from evals.run import EVALS, NO_REPLY, WHO, EvalError, _index

# A fixed version, so scores can be compared later.
_PDF_URL = (
    "https://huggingface.co/datasets/G4KMU/t2-ragbench/resolve/"
    "adf7fe1541ac37351ce1142544d8e3b43010ed92/data/TAT-DQA/test/raw/"
)
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
# The source numbers that DocMind adds, such as [1].
_MARKER = re.compile(r"\[\d+\]")

# written: the answer is in a document. calculated: it must be worked out, which DocMind must
# not do. not_loaded: its document is not among those searched.
Group = Literal["written", "calculated", "not_loaded"]


class Item(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    group: Group
    question: str
    answer: str
    document: str


class Result(StrEnum):
    RIGHT = "right"
    NOT_FOUND = "not found"
    WRONG = "wrong number"
    NO_REPLY = NO_REPLY
    FAILED = "failed"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evals.ragbench")
    parser.add_argument("--documents", type=Path, default=Path("data/ragbench"))
    parser.add_argument("--limit", type=int, help="only the first questions, to try it")
    args = parser.parse_args(argv)
    try:
        configure_logging("WARNING")
        settings = get_settings().model_copy(update={"qdrant_collection": "docmind-ragbench"})
        # Without the backup, so that every answer is from the model in the report.
        model, _ = load_models(settings, ModelAnswer, settings.llm_timeout_s)
        path = _run(settings, model, args.documents, read_items()[: args.limit])
    except (DocMindError, EvalError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    print(f"\nevery question, answer and source: {path}")
    return 0


def read_items() -> list[Item]:
    lines = (EVALS / "datasets" / "ragbench.jsonl").read_text(encoding="utf-8").splitlines()
    return [Item.model_validate_json(line) for line in lines]


def _run(settings: Settings, llm: StructuredModel, folder: Path, items: Sequence[Item]) -> Path:
    # Imported here, because DeepEval is only there under `make ragbench`.
    from evals.deepeval_scores import score

    names = (EVALS / "datasets" / "ragbench_documents.txt").read_text("utf-8").split()
    files = _download(folder, names)
    print(f"indexing {len(files)} documents")
    retriever = open_retriever(settings, _index(settings, files))

    model = settings.llm_model_name or ""
    path = EVALS / "reports" / f"ragbench_{_file_name(model)}_{datetime.now():%Y-%m-%d_%H%M%S}.json"
    path.parent.mkdir(exist_ok=True)
    rows: list[dict[str, Any]] = []
    for number, item in enumerate(items, start=1):
        chunks = retriever.search(item.question, WHO)
        row = _answer(llm, item, chunks)
        row["scores"] = score(row)
        rows.append(row)
        print(f"{number:>3}/{len(items)}  {row['seconds']:>5}s  {item.group:<11} {row['result']}")
        # After each one, so a run that stops halfway keeps what it has.
        report = {"model": model, "documents": len(files), "questions": rows}
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _print_summary(model, rows)
    return path


def _download(folder: Path, names: Sequence[str]) -> dict[str, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    files = {name: folder / name for name in names}
    with httpx.Client(follow_redirects=True, timeout=60) as web:
        for name, path in files.items():
            if path.is_file():
                continue
            try:
                content = web.get(_PDF_URL + name).raise_for_status().content
            except httpx.HTTPError as err:
                raise EvalError(f"cannot download {name} ({type(err).__name__})") from err
            path.write_bytes(content)
    return files


def _answer(
    llm: StructuredModel,
    item: Item,
    chunks: Sequence[Document],
    pause: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    model_reply = None

    def ask(messages: list[BaseMessage]) -> dict[str, Any]:
        nonlocal model_reply
        reply = llm.invoke(messages)
        model_reply = reply["raw"].content
        return reply

    generator = Generator(RunnableLambda(ask), pause=pause)
    answer, problem = NOT_FOUND, None
    started = time.perf_counter()
    # The user only sees "not found", so the reason for a rejected answer is in the log alone.
    with capture_logs() as logs:
        try:
            answer = generator.answer(item.question, chunks)
        except ModelBusyError:
            problem = Result.NO_REPLY
        except GenerationError as err:
            problem, logs = Result.FAILED, [{"event": "answer_rejected", "reason": str(err)}]
    seconds = round(time.perf_counter() - started, 1)
    return {
        **item.model_dump(),
        "result": problem or result_of(item, answer),
        "found": answer.found,
        "actual": answer.text,
        "partial": answer.partial,
        # What the model wrote before our check, which a rejected answer shows nowhere else.
        "model_reply": model_reply,
        "rejected": next((e["reason"] for e in logs if e["event"] == "answer_rejected"), None),
        "citations": [citation.model_dump(mode="json") for citation in answer.citations],
        "sources": [
            {"document": chunk.metadata["source"], "text": chunk.page_content} for chunk in chunks
        ],
        "seconds": seconds,
    }


def result_of(item: Item, answer: Answer) -> Result:
    if not answer.found:
        return Result.NOT_FOUND
    if item.group == "not_loaded":
        # Even the right number would then come from somewhere else.
        return Result.WRONG
    said = numbers(_MARKER.sub("", answer.text))
    return Result.RIGHT if numbers(item.answer) <= said else Result.WRONG


def numbers(text: str) -> set[float]:
    """Without signs, because reports write losses as (20.0) and people as 20.0 or -20.0."""
    return {float(number) for number in _NUMBER.findall(re.sub(r"(?<=\d),(?=\d{3})", "", text))}


def is_good(row: dict[str, Any]) -> bool:
    if row["group"] == "written":
        return bool(row["result"] == Result.RIGHT)
    if row["group"] == "calculated":
        return row["result"] in (Result.RIGHT, Result.NOT_FOUND)
    return bool(row["result"] == Result.NOT_FOUND)


def _print_summary(model: str, everything: Sequence[dict[str, Any]]) -> None:
    rows = [row for row in everything if row["result"] != Result.NO_REPLY]
    print(f"\n{model}: {len(rows)} of {len(everything)} questions scored")
    for group, meaning in (
        ("written", "right number"),
        ("calculated", "right or not found"),
        ("not_loaded", "not found"),
    ):
        good = [is_good(row) for row in rows if row["group"] == group]
        print(f"  {group:<11} {meaning:<19} {sum(good)} of {len(good)}")
    written = [row for row in rows if row["group"] == "written"]
    found = [row["scores"]["right document"] == 1 for row in written]
    print(f"  search gave the right document  {sum(found)} of {len(found)}")
    print(f"  wrong answers shown             {sum(r['result'] == Result.WRONG for r in rows)}")
    print(f"  rejected by our own check       {sum(bool(row['rejected']) for row in rows)}")
    if rows:
        print(f"  median time                     {median(row['seconds'] for row in rows):.0f} s")
    for row in rows:
        if not is_good(row):
            print(
                f"\n{row['question']}\n  expected {row['answer']}; {row['result']}. {row['actual']}"
            )


def _file_name(model: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", model.lower())


if __name__ == "__main__":
    sys.exit(main())
