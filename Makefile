.PHONY: install test lint fmt typecheck audit

install:
	uv sync

test:
	uv run pytest -q tests/unit

lint:
	uv run ruff check .
	uv run ruff format --check .

fmt:
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run mypy src

audit:
	uv run pip-audit --skip-editable
