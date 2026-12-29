.PHONY: eval-web eval-email eval-database install test lint fmt typecheck audit test-integration up up-all down run eval eval-answers ragbench

# Every answer model's library, for development. A client needs only `uv sync --extra claude`.
install:
	uv sync --all-extras

test:
	uv run pytest -q tests/unit

# Start and stop Qdrant. Its data is kept in a Docker volume.
up:
	docker compose up -d --wait qdrant

# Qdrant and the API in Docker, instead of `make run`. Reads .env when it starts.
# If port 8000 is taken: DOCMIND_PORT=8001 make up-all
up-all:
	docker compose up -d --build --wait

down:
	docker compose down

# The API, for this machine only. The access log is off because addresses hold document names.
run:
	uv run uvicorn --factory docmind.api.app:create_app --port 8000 --no-access-log

# Scores on evals/datasets/golden_qa.jsonl and the documents in data/eval. Needs `make up`.
# To try it: make eval ARGS="--documents evals/example/documents --questions evals/example/questions.jsonl"
# Some questions only: ARGS="--only 1-12"
eval:
	uv run python -m evals.run $(ARGS)

# Can the answer model choose the right database query? Calls it once for each question.
eval-database:
	uv run python -m evals.database $(ARGS)

# Are the main points of 12 made-up emails there, and do the 3 attacks fail? One call for each.
eval-email:
	uv run python -m evals.email

# 10 questions to the live web (10 Tavily credits), and 3 made-up pages with attacks.
# Only the attacks, without Tavily: ARGS="--attacks"
eval-web:
	uv run python -m evals.web $(ARGS)

# Also calls the answer model, which costs money and sends it extracts of the documents.
eval-answers:
	uv run python -m evals.run --answers $(ARGS)

# Questions on real financial reports (T2-RAGBench), scored with DeepEval. Needs `make up`.
# DeepEval is not a dependency, because it needs older versions of libraries that DocMind uses.
# Downloads 37 MB to data/ragbench the first time. To try it: make ragbench ARGS="--limit 3"
ragbench:
	uv run --with deepeval==4.3.7 python -m evals.ragbench $(ARGS)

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
	uv run mypy src evals

audit:
	uv run pip-audit --skip-editable
