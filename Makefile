.PHONY: install test lint fmt typecheck audit test-integration

install:
	uv sync

test:
	uv run pytest -q tests/unit

# Real models. Downloads about 70 MB to data/models the first time.
test-integration:
	uv run pytest -q tests/integration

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
