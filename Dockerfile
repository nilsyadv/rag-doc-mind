# The API, with the library of one answer model. Start it with `make up-all`.

FROM python:3.12-slim-trixie AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# claude, gemini, grok, deepseek, groq or ollama. Build again after changing it.
ARG LLM_PROVIDER=claude

# The libraries come first, so that a change in our own code does not install them again.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra "$LLM_PROVIDER" --no-install-project
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra "$LLM_PROVIDER" --no-editable


FROM python:3.12-slim-trixie
RUN useradd --create-home --uid 1000 docmind && install -d -o docmind -g docmind /data
COPY --from=build /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 DOCMIND_DATA_DIR=/data
USER docmind
WORKDIR /home/docmind
# The search models are downloaded to it on the first start.
VOLUME /data
EXPOSE 8000
# The access log is off because addresses hold document names.
CMD ["uvicorn", "--factory", "docmind.api.app:create_app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
