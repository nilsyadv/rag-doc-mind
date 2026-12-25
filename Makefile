.PHONY: install test lint fmt typecheck audit test-integration up down run

# Every answer model's library, for development. A client needs only `uv sync --extra claude`.
install:
	uv sync --all-extras

test:
	uv run pytest -q tests/unit

# Start and stop Qdrant. Its data is kept in a Docker volume.
up:
	docker compose up -d --wait qdrant

down:
	docker compose down

# The API, for this machine only. The access log is off because addresses hold document names.
run:
	uv run uvicorn --factory docmind.api.app:create_app --port 8000 --no-access-log

# Real models and a real Qdrant, so run `make up` first.
# Downloads about 70 MB to data/models the first time.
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
