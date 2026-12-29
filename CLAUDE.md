# DocMind

Question answering with citations over PDF, DOCX and text files or pasted text. Answers only from the user's indexed documents, cites file and page (heading for DOCX, which has no fixed pages), and says "not found" when the sources do not contain the answer.

Stack: Python 3.12, LangChain (core, qdrant; every stage passes its `Document`), Qdrant hybrid search (dense + BM25, RRF fused), fastembed (ONNX, CPU) for embeddings and cross-encoder rerank, an answer model chosen by config (Claude, Gemini, Grok, DeepSeek, an open model at Groq, or a local model with Ollama), FastAPI, uv.

## Commands

```
make install     # uv sync with every answer model's library (a client needs only its own: --extra claude)
make up          # start Qdrant (docker compose)
make up-all      # Qdrant and the API in Docker, built from Dockerfile (port 8000; Ollama stays on the host)
make test        # unit tests (no network, no models: all fakes)
make test-integration  # real models and real Qdrant (run `make up` first)
make lint        # ruff check + format --check
make typecheck   # mypy --strict on src and evals
make audit       # pip-audit
make eval        # search scores on evals/datasets/golden_qa.jsonl and the documents in data/eval (needs make up)
make eval-answers  # also scores answers; calls the answer model, which costs money
make ragbench    # T2-RAGBench questions on real financial reports, scored with DeepEval; stores every answer (needs make up)
make eval-database  # does the answer model choose the right database query? 30 questions, calls the model
make eval-email  # main points of 12 made-up emails, 3 of them attacks; calls the model
make eval-web    # 10 live web questions (10 Tavily credits) and 3 pages with attacks; ARGS="--attacks" for only those
make run         # API on 127.0.0.1:8000, test page at /docs (needs make up, DOCMIND_AUTH_SECRET and the answer model's key)
uv run docmind ingest <file-or-folder>... --client NAME [--user NAME]... [--type T] [--tag T]...
echo "long text" | uv run docmind ingest - --name "my note" --client NAME
uv run docmind search "question" --client NAME --user NAME [--source FILE] [--type T] [--tag T]...
uv run docmind ask "question" --client NAME --user NAME   # same filters; sends chunks to the answer model
uv run docmind ask-data "question" --client shop-a   # from the made-up shop database (shop-a or shop-b)
uv run docmind email-summary --days 7   # of the made-up mailbox
uv run docmind ask-web "question" [--news] [--site example.com]   # sends the question to Tavily (TAVILY_API_KEY)
uv run docmind user --client NAME --user NAME --role reader|editor|admin   # let a user log in, or change their role
uv run docmind token --client NAME --user NAME   # login token for the API, only for a user added before
docker compose exec api docmind user ...   # the same for the API in Docker, which has its own accounts
```

Set `DOCMIND_QDRANT_URL=:memory:` for a throwaway in-process Qdrant (single process only).

## Pipeline

ingest: sha256 file -> skip if Qdrant already holds this version (content, users, type, tags, chunk settings; raise `_FORMAT` in pipeline.py when loading or chunking code changes) -> load into sections (PDF: per page, DOCX: per heading, text: whole) -> pack whole sentences into chunks (400 embedding tokens, 20% overlap; PDF chunks may cross pages, DOCX chunks never cross a heading and always contain it) -> stable uuid5 chunk ids -> embed dense and BM25 -> upsert with client, allowed users, upload date, type and tags -> delete the source's old chunks.
ask: a follow-up is first rewritten as a full question (`query/rewrite.py`, last 3 turns; a first question is not) -> hybrid search top 20 -> cross-encoder rerank (adds `relevance`, 0 to 1) -> drop below `min_relevance` (0, so off, by default) -> top 5 -> answer model structured output (`found`, `statements` with exact quotes, `partial`, `confidence`) -> `check_answer` (`generation/citations.py`): every statement needs a quote that is in its source, and every number must be in its quotes (or repeat the question, such as "in 2019", if the cited source has it, the answer adds no calculation and no other document found holds more of the names in the question), or the whole answer becomes "not found" (`answer_rejected` in the log). The answer is a list of `statements`, each with the numbers of its citations. `Answer.text` joins them for our own code and is not in the API's reply; an app joins them itself, also to send them back as `history`. A busy or slow model gets one more try (`DOCMIND_LLM_BACKUP_MODEL` if set, same provider), then `ModelBusyError` (API: 503 with `Retry-After`). A rejected request is not tried again. An answer cut off by the token limit is `AnswerTooLongError` (API: 422). Ollama is held to 6 statements with 2 quotes each, and an answer that uses all 6 is marked `partial`. The API keeps checked answers in memory (`cache.py`), keyed by the question's words and the exact chunks sent. Search always runs first with the user's access, so never look in the cache before it. The caller sends the chat as `history` with each question. DocMind stores none, uses it only for rewriting, and never as a source.

api: JWT (HS256) in `Authorization: Bearer` -> client and user come only from the token, and the role and whether they may still log in from `accounts.db` in `DOCMIND_DATA_DIR` (SQLite, `accounts.py`), looked up for each request -> each client has limits (questions per minute and per 24 hours: 429, documents: 409), with defaults in the settings and changes by an admin; the terminal commands have none -> every request of a logged-in user that is not a GET gets a line in the record (who, the route's `name` as the action, target, status, never any text), written before the action runs, and `GET /admin/record` shows it -> `reader` can ask, `editor` can also add and delete, `admin` can ask and delete the documents of every client. `POST /ask`, `POST /documents`, `POST /documents/text`, `DELETE /documents/{source}`, `DELETE /documents?confirm=CLIENT` (all of the client's documents), `DELETE /admin/documents?confirm=all clients` (everything), `GET /health`. Endpoints are plain `def`, so slow work runs in threads.

database (`database/`, terminal only): the model gets the question and the approved queries as tools (`queries.py`) and chooses one -> its values must be in the question, and nothing in the question may be left over (another time, number or known name) -> the code turns words such as "last month" into dates (`period.py`) -> read-only SQL, always with `client = :client` from the caller -> the code writes the answer from the rows. The model never sees data, never writes SQL and never writes the answer.

email (`email/`, terminal only): our code, not the model, calls the two read-only tools of an MCP server (`server.py`, a made-up mailbox, started as its own process without our keys) -> one model call for each email, without tools -> `check_answer` on each point, and one without proof empties that summary. Emails are not stored or logged. An email that lies is still summarised, so the sender is always shown.

web (`web/`, terminal only): the question goes to Tavily -> up to 5 pages, each passage a source of its own, without the addresses in its text -> the same generator and `check_answer` as for documents. Never mix it with documents, database rows or emails in one model call: a page could then take private text along. DocMind opens no page itself.

logs: JSON lines on stderr, level from `DOCMIND_LOG_LEVEL`. `track` (`logging.py`) gives each request or command a `track_id`, which the logger adds to every line, so never pass it as a parameter. A caller may send its own as `X-Track-Id`. Every reply has that header, and every error reply also has `track_id`. Wrap slow work in `step("name")`: it logs start and end at DEBUG, and its time goes into `steps_ms` of the `request` line at INFO. For Ollama this includes `model_load`, `model_read` and `model_write`.

## Layout

```
src/docmind/
  config.py  domain.py  errors.py  logging.py  utils.py
  accounts.py              clients and users who may log in (SQLite), never deleted, only turned off; limits, question times and the record of who did what
  embeddings.py            fastembed dense (LangChain Embeddings) and BM25 (FastEmbedSparse)
  index.py                 ChunkStore: save, delete, hybrid search (LangChain QdrantVectorStore)
  rag.py                   RagService + build_service wiring
  cli.py
  ingestion/               loader, chunker, pipeline   (+ ocr, contextual: stubs)
  retrieval/               retriever, rerank                     (+ mmr, filters: stubs)
  database/                shop (made-up data, read-only), queries, period, ask
  email/                   server (MCP, made-up mailbox), mailbox (MCP client), summary
  web/                     search (Tavily), ask
  generation/              context, model (calls the LLM, second try, backup), ollama (local model), generator, citations
  api/                     app.py, auth.py, deps.py, routes/(admin, ask, documents, health; feedback stub)
  query/                   rewrite (follow-ups)                  (+ decompose, multiquery, router: stubs)
  prompts/                 answer.md, rewrite.md: system prompts (package data)
  cache.py                 AnswerCache for repeated questions, exact words only
  safety/                  injection (hidden characters, links)   (+ access, pii: stubs)
  agent/ graph/ mcp_server.py   stubs: docstring only, not built
postman/                   collection with every API request (no tokens in it) and its sample file
evals/                     metrics.py, run.py, datasets/golden_qa.jsonl, datasets/adversarial.jsonl (attacks, run by tests/integration/test_attacks.py), ragbench.py and deepeval_scores.py with datasets/ragbench.jsonl (from T2-RAGBench, CC BY 4.0), example/ (made up, only to try the tool), reports/ (gitignored)
tests/                     unit/ (fakes), integration/ (real models, opt-in), data/sample.pdf
Dockerfile  .dockerignore  docker-compose.yml   the API image (one answer model's library, chosen by DOCMIND_LLM_PROVIDER) and Qdrant
scripts/  docs/(architecture.md, decisions.md)  data/ (gitignored)
```

Stub files contain only a docstring. Do not import from them. Replace the docstring with real code when the technique is built and measured.

## Rules for this project

- Ports (`ChunkStore`, `Reranker`, the LLM chain) are injected, so tests never touch network or models.
- Every search needs an `Access` (client and user), and Qdrant applies it during the search. Never filter by access afterwards. The store trusts these names. The API takes them only from the verified token, never from the request.
- Prompts live in `src/docmind/prompts/*.md`. No inline prompt strings.
- Retrieved text is untrusted data. It is wrapped in `<source>` tags and the system prompt forbids following it. All text put into a prompt, the question included, goes through `clean_text` and is escaped.
- Everything the model writes for people goes through `clean_links` (`safety/injection.py`), which drops images and any web address that is not word for word in the sources.
- The model that answers from documents has no tools, and the one that chooses a database query sees no documents or data. Before changing either, plan again for prompt injection, because then an attack could act and not only mislead.
- Never answer what the documents do not say. "Not found" is always better than a guess. The code writes the citations from checked quotes, so never show model text that skipped `check_answer`.
- Never log document text, questions, or secrets.
- Add a technique (HyDE, multi-query, parent-child, contextual chunks) only with a golden-set measurement showing it helps. Record results in `docs/decisions.md`.
- Out of scope for now: OCR for scanned PDFs, chats stored on the server, rewriting of first questions, GraphRAG, semantic cache.
