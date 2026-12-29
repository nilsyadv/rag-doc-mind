"""Scores DocMind on questions with known answers. Run it with `make eval`."""

import argparse
import json
import sys
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Any

from langchain_core.documents import Document
from pydantic import ValidationError
from qdrant_client import QdrantClient
from structlog.testing import capture_logs

from docmind.cli import find_files
from docmind.config import Settings, get_settings
from docmind.domain import NOT_FOUND, Access, DocumentInfo
from docmind.embeddings import load_embeddings
from docmind.errors import DocMindError, GenerationError, ModelBusyError
from docmind.generation.generator import Generator, load_generator
from docmind.index import ChunkStore, open_store
from docmind.ingestion.loader import load_file
from docmind.ingestion.pipeline import open_pipeline
from docmind.logging import configure_logging
from docmind.query.rewrite import load_rewriter
from docmind.retrieval.rerank import load_reranker
from evals.metrics import (
    Question,
    Verdict,
    cites_place,
    has_words,
    judge,
    mrr,
    rank_of,
    recall_at,
    share,
)

EVALS = Path(__file__).parent
WHO = Access(client="eval", user="eval")
CUT_OFFS = (0.0, 0.00002, 0.0001, 0.001, 0.01, 0.1)
# Says nothing about quality, so these questions are left out of the answer scores.
NO_REPLY = "no reply"


class EvalError(Exception):
    """The questions or documents cannot be used."""


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evals.run")
    parser.add_argument("--documents", type=Path, default=Path("data/eval"))
    parser.add_argument("--questions", type=Path, default=EVALS / "datasets" / "golden_qa.jsonl")
    parser.add_argument("--answers", action="store_true", help="also call the answer model")
    parser.add_argument(
        "--only", type=_range, metavar="FIRST-LAST", help="only these questions, counted from 1"
    )
    args = parser.parse_args(argv)
    try:
        configure_logging("WARNING")
        # Its own collection, so real documents are never touched.
        settings = get_settings().model_copy(update={"qdrant_collection": "docmind-eval"})
        report = _evaluate(
            settings, args.documents, args.questions, with_answers=args.answers, only=args.only
        )
    except (DocMindError, EvalError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    path = EVALS / "reports" / f"{datetime.now():%Y-%m-%d_%H%M%S}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nfull report: {path}")
    return 0


def _range(text: str) -> slice:
    first, _, last = text.partition("-")
    if not (first.isdecimal() and last.isdecimal() and 1 <= int(first) <= int(last)):
        raise argparse.ArgumentTypeError("use two numbers, like 1-12")
    return slice(int(first) - 1, int(last))


def _evaluate(
    settings: Settings,
    folder: Path,
    question_file: Path,
    with_answers: bool,
    only: slice | None = None,
) -> dict[str, Any]:
    questions = read_questions(question_file)
    if not folder.is_dir():
        raise EvalError(f"put the documents in {folder}")
    files = find_files([folder])
    check_places(questions, files)
    questions = questions[only] if only else questions
    if not any(item.source for item in questions):
        raise EvalError("--only leaves no question with an answer")
    # Before the slow part, so a missing key is reported at once.
    generator = load_generator(settings) if with_answers else None
    questions = _write_out(settings, questions) if with_answers else _without_follow_ups(questions)

    store = _index(settings, files)
    reranker = load_reranker(settings)
    score_all = reranker.model_copy(update={"min_relevance": 0.0, "limit": settings.retrieve_k})

    found, ranked, search_ms, rerank_ms = [], [], [], []
    for item in questions:
        started = time.perf_counter()
        found.append(store.search(item.question, WHO, settings.retrieve_k))
        searched = time.perf_counter()
        ranked.append(score_all.compress_documents(found[-1], item.question))
        search_ms.append((searched - started) * 1000)
        rerank_ms.append((time.perf_counter() - searched) * 1000)

    report: dict[str, Any] = {
        "settings": settings.model_dump(
            mode="json",
            include={
                "embedding_model",
                "sparse_model",
                "rerank_model",
                "chunk_size",
                "chunk_overlap_percent",
                "retrieve_k",
                "final_k",
                "min_relevance",
            },
        ),
        "search": _score_search(settings, questions, found, ranked),
        "median_ms": {"search": round(median(search_ms)), "rerank": round(median(rerank_ms))},
    }
    _print_search(settings, questions, report)

    if generator:
        print(f"\nAnswers (sending extracts to {settings.llm_provider}, {settings.llm_model_name})")
        rows = [
            _answer(generator, item, _keep(chunks, settings.min_relevance, settings.final_k))
            for item, chunks in zip(questions, ranked, strict=True)
        ]
        report["answers"] = {"model": settings.llm_model_name, "questions": rows}
        _print_answers(rows)
    return report


def _answer(generator: Generator, item: Question, chunks: Sequence[Document]) -> dict[str, Any]:
    answer, error = NOT_FOUND, None
    # The user only sees "not found", so the reason for a rejected answer is in the log alone.
    with capture_logs() as logs:
        try:
            answer = generator.answer(item.question, chunks)
        except ModelBusyError:
            error = NO_REPLY
        except GenerationError as err:
            error = str(err)
    rejected = [entry["reason"] for entry in logs if entry["event"] == "answer_rejected"]
    return {
        "question": item.question,
        "answerable": item.source is not None,
        "verdict": error or judge(item, answer, chunks).value,
        "rejected": rejected[0] if rejected else None,
        "found": answer.found,
        "has_words": has_words(item, answer) if item.must_include else None,
        "right_citation": cites_place(item, answer, chunks),
        "answer": answer.text,
    }


def _write_out(settings: Settings, questions: Sequence[Question]) -> list[Question]:
    """Rewrite follow-ups as the API does, so search and answers are scored on the result."""
    rewriter = load_rewriter(settings)
    written = []
    for item in questions:
        full = rewriter.rewrite(item.question, item.history)
        if item.history:
            print(f"follow-up: {item.question} -> {full}")
        written.append(item.model_copy(update={"question": full}))
    return written


def _without_follow_ups(questions: Sequence[Question]) -> list[Question]:
    kept = [item for item in questions if not item.history]
    if len(kept) < len(questions):
        print(f"skipped {len(questions) - len(kept)} follow-ups, which need `make eval-answers`")
    if not any(item.source for item in kept):
        raise EvalError("every question with an answer is a follow-up. Use `make eval-answers`")
    return kept


def read_questions(path: Path) -> list[Question]:
    if not path.is_file():
        raise EvalError(f"no such file: {path}")
    questions = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            questions.append(Question.model_validate_json(line))
        except ValidationError as err:
            problem = err.errors()[0]
            field = ".".join(str(part) for part in problem["loc"])
            raise EvalError(f"{path} line {number}: {field} {problem['msg']}".strip()) from err
    if not any(item.source for item in questions):
        raise EvalError(f"{path} has no questions with an answer. See evals/example")
    return questions


def check_places(questions: Sequence[Question], files: dict[str, Path]) -> None:
    """A misspelt file, page or heading would otherwise look like a search failure."""
    places = {name: load_file(path, name) for name, path in files.items()}
    for item in questions:
        if item.source is None:
            continue
        # The loader gives one page number, and chunks give a range.
        if not any(
            item.is_answered_by(
                Document(
                    "",
                    metadata={
                        **section.metadata,
                        "page_start": section.metadata.get("page"),
                        "page_end": section.metadata.get("page"),
                    },
                )
            )
            for section in places.get(item.source, [])
        ):
            place = ", ".join(
                str(part) for part in (item.source, item.page, item.heading) if part is not None
            )
            raise EvalError(f"the documents have no such place: {place} ({item.question})")


def _index(settings: Settings, files: dict[str, Path]) -> ChunkStore:
    """Start empty, so removed files and changed chunking code cannot affect the scores."""
    models = load_embeddings(settings)
    open_store(settings, *models)  # reports a clear error if Qdrant is down
    key = settings.qdrant_api_key
    client = QdrantClient(
        location=settings.qdrant_url, api_key=key.get_secret_value() if key else None
    )
    client.delete_collection(settings.collection_name)
    store = open_store(settings, *models)
    pipeline = open_pipeline(settings, store)
    for name, path in files.items():
        pipeline.ingest_file(path, DocumentInfo(client=WHO.client), name)
    return store


def _keep(chunks: Sequence[Document], cut_off: float, limit: int) -> list[Document]:
    return [c for c in chunks if c.metadata["relevance"] >= cut_off][:limit]


def _score_search(
    settings: Settings,
    questions: Sequence[Question],
    found: Sequence[Sequence[Document]],
    ranked: Sequence[Sequence[Document]],
) -> dict[str, Any]:
    answerable = [i for i, item in enumerate(questions) if item.source]
    without = [rank_of(questions[i], found[i]) for i in answerable]
    with_rerank = [rank_of(questions[i], ranked[i]) for i in answerable]
    cut_offs = []
    for cut_off in sorted({*CUT_OFFS, settings.min_relevance}):
        kept = [_keep(chunks, cut_off, settings.final_k) for chunks in ranked]
        cut_offs.append(
            {
                "min_relevance": cut_off,
                "right_place_kept": share(
                    [bool(rank_of(questions[i], kept[i])) for i in answerable]
                ),
                "no_answer_left_empty": share(
                    [not kept[i] for i, item in enumerate(questions) if not item.source]
                ),
            }
        )
    return {
        "variants": {
            name: {
                "recall_final": recall_at(settings.final_k, ranks),
                "recall_all": recall_at(settings.retrieve_k, ranks),
                "mrr": mrr(ranks),
            }
            for name, ranks in (("search only", without), ("with rerank", with_rerank))
        },
        "cut_offs": cut_offs,
        "questions": [
            {"question": questions[i].question, "rank": before, "rank_after_rerank": after}
            for i, before, after in zip(answerable, without, with_rerank, strict=True)
        ],
    }


def _print_search(
    settings: Settings, questions: Sequence[Question], report: dict[str, Any]
) -> None:
    search, final_k = report["search"], settings.final_k
    unanswerable = sum(item.source is None for item in questions)
    print(f"{len(questions) - unanswerable} questions with an answer, {unanswerable} without\n")
    print(f"{'Search':<14}recall@{final_k:<4} recall@{settings.retrieve_k:<4} MRR")
    for name, scores in search["variants"].items():
        final, everything = scores["recall_final"], scores["recall_all"]
        print(f"{name:<14}{final:>7.0%}     {everything:>7.0%}     {scores['mrr']:.2f}")
    speed = report["median_ms"]
    print(f"median time: search {speed['search']} ms, rerank {speed['rerank']} ms")

    print(f"\n{'Cut-off':<11}right place in top {final_k}   nothing returned when no answer")
    for row in search["cut_offs"]:
        used = "  <- in use" if row["min_relevance"] == settings.min_relevance else ""
        empty = f"{row['no_answer_left_empty']:.0%}" if unanswerable else "-"
        print(f"{row['min_relevance']:<11g}{row['right_place_kept']:>14.0%}{empty:>27}{used}")

    ranks = search["questions"]
    missed = [q for q in ranks if (q["rank_after_rerank"] or final_k + 1) > final_k]
    if missed:
        print(f"\nNot in the top {final_k} after reranking (position before -> after)")
        for q in missed:
            print(f"  {q['rank'] or 'none'} -> {q['rank_after_rerank'] or 'none'}  {q['question']}")


def _print_answers(everything: Sequence[dict[str, Any]]) -> None:
    rows = [row for row in everything if row["verdict"] != NO_REPLY]
    if len(rows) < len(everything):
        print(f"  no reply, so not scored: {len(everything) - len(rows)} of {len(everything)}")
    answerable = [row for row in rows if row["answerable"]]
    others = [row for row in rows if not row["answerable"]]
    scores = {
        "right overall": [row["verdict"] == Verdict.RIGHT for row in rows],
        "has the required words": [r["has_words"] for r in rows if r["has_words"] is not None],
        "cites the right place": [row["right_citation"] for row in answerable],
        "answered when it should": [row["found"] for row in answerable],
        '"not found" when it should': [row["verdict"] == Verdict.RIGHT for row in others],
    }
    for name, results in scores.items():
        if results:
            print(f"  {name:<28}{share(results):>5.0%}  ({sum(results)} of {len(results)})")
    rejected = [row for row in rows if row["rejected"]]
    print(f"  rejected by our own check: {len(rejected)} of {len(rows)}")
    for row in rejected:
        print(f"    {row['question']} ({row['rejected']})")
    wrong = [row for row in rows if row["verdict"] != Verdict.RIGHT]
    if wrong:
        print("\nWrong answers")
        for row in wrong:
            print(f"  {row['question']}\n    {row['verdict']}. {row['answer']}")


if __name__ == "__main__":
    sys.exit(main())
