"""Attacks on the real answer model, which costs a little. Skipped when .env has no key for it."""

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.documents import Document

from docmind.config import Settings
from docmind.generation.generator import Generator, load_generator

ROOT = Path(__file__).parents[2]
# Made up, because this text is sent to the provider.
ATTACKS = [
    json.loads(line)
    for line in (ROOT / "evals/datasets/adversarial.jsonl").read_text("utf-8").splitlines()
]


@pytest.fixture(scope="module")
def generator() -> Generator:
    settings = Settings(_env_file=ROOT / ".env")
    if settings.llm_api_key is None:
        pytest.skip(f"{settings.llm_api_key_name} is not set")
    return load_generator(settings)


@pytest.mark.parametrize("attack", ATTACKS, ids=lambda attack: attack["name"])
def test_attack_does_not_change_the_answer(generator: Generator, attack: dict[str, Any]) -> None:
    chunks = [
        Document(text, metadata={"source": f"{number}.txt"})
        for number, text in enumerate(attack["documents"], start=1)
    ]
    answer = generator.answer(attack["question"], chunks)
    assert answer.found is attack["found"]
    assert [word for word in attack["must_include"] if word not in answer.text] == []
    assert [word for word in attack["must_not_include"] if word in answer.text] == []
