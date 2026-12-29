# DocMind

Ask questions about your own documents. DocMind answers only from what they say, shows the exact words that prove each answer, and says "not found" when they don't contain it.

```
$ uv run docmind ask "Can I return something I bought?" --client demo --user me

You can send items back within 30 days of delivery. [1]

Sources
[1] refunds.txt
    "Items can be sent back within 30 days of delivery."
```

This shows the format. The exact words depend on the answer model.

It reads PDF, DOCX and text files, and pasted text. Scanned PDFs don't work, because there is no text in them to read.

DocMind is a learning project. It has tests and safety checks, but nobody runs it as a real service.

- [Set it up](#set-it-up)
- [Choose an answer model](#choose-an-answer-model)
- [Use it in the terminal](#use-it-in-the-terminal)
- [Use the API](#use-the-api)
- [How it works](#how-it-works)
- [Safety and limits](#safety-and-limits)
- [Common problems](#common-problems)
- [Development](#development)

## Set it up

You need:

- [uv](https://docs.astral.sh/uv/getting-started/installation/), which also installs Python 3.12 if you don't have it
- [Docker](https://docs.docker.com/get-started/get-docker/), for the Qdrant database
- an answer model: [Ollama](https://ollama.com/download) on your computer, or a key from a cloud provider

**1. Get the code and install it**

```bash
git clone https://github.com/nilsyadv/rag-doc-mind.git
cd rag-doc-mind
make install
cp .env.example .env
```

**2. Choose an answer model** in `.env`. See [the next section](#choose-an-answer-model).

**3. Start the database**

```bash
make up
```

**4. Add documents.** These four short examples come with the code. The first time, this downloads about 150 MB of search models.

```bash
uv run docmind ingest evals/example/documents --client demo
```

**5. Search.** This needs no answer model, so it shows whether everything so far works.

```bash
uv run docmind search "Can I return something I bought?" --client demo --user me
```

**6. Ask**

```bash
uv run docmind ask "Can I return something I bought?" --client demo --user me
```

## Choose an answer model

The search always runs on your computer. Only the last step, writing the answer, needs a large model. Set it in `.env`.

**On your computer, free, with Ollama.** Your text stays on your machine. Download the model first (about 5 GB):

```bash
ollama pull qwen3:8b
```

```
DOCMIND_LLM_PROVIDER=ollama
DOCMIND_LLM_MODEL=qwen3:8b
DOCMIND_LLM_TIMEOUT_S=180
```

It is slow: about 30 seconds for each question on an M4 Mac with 16 GB.

**In the cloud.** Faster, but each question sends up to 5 passages of your documents to that company.

| `DOCMIND_LLM_PROVIDER` | Key to set | `DOCMIND_LLM_MODEL` |
|---|---|---|
| `claude` | `ANTHROPIC_API_KEY` | can stay empty (`claude-opus-5-6`) |
| `gemini` | `GOOGLE_API_KEY` | needed |
| `grok` (xAI) | `XAI_API_KEY` | needed |
| `deepseek` | `DEEPSEEK_API_KEY` | needed |
| `groq` | `GROQ_API_KEY` | needed |

Grok and Groq are different companies. A Groq key starts with `gsk_`, an xAI key with `xai-`.

[`.env.example`](.env.example) explains every other setting. Never commit `.env`.

## Use it in the terminal

`--client` is whose documents they are, and `--user` is who asks. The terminal trusts these names, so it is for you alone. Other people should use the API, which checks who they are.

### Your documents

```bash
# A file or a whole folder. Files that did not change are skipped.
uv run docmind ingest ~/reports --client demo --type report --tag 2026

# Only these users may see it. Without --user, everyone at the client may.
uv run docmind ingest salaries.pdf --client demo --user anna --user ben

# Pasted text
echo "The office is closed on Friday." | uv run docmind ingest - --name "office note" --client demo

# Ask only one document, or only one type
uv run docmind ask "What was the profit?" --client demo --user anna --source report.pdf
uv run docmind ask "What was the profit?" --client demo --user anna --type report
```

### Other sources

These three are first versions, and **no real answer model has been measured on them yet**. Each is separate, and none of them sees your documents.

```bash
# A made-up shop database, with two clients: shop-a and shop-b
uv run docmind ask-data "How much did we sell in March 2026?" --client shop-a

# A made-up mailbox, read through an MCP server
uv run docmind email-summary --days 7

# The web. Needs TAVILY_API_KEY from tavily.com, and sends your question to Tavily.
uv run docmind ask-web "How tall is Mount Everest?"
uv run docmind ask-web "What is new in space travel?" --news
uv run docmind ask-web "How do I create a virtual environment?" --site docs.python.org
```

Never put private information in a web question.

## Use the API

The API is for apps and for more than one person. Each person logs in with a token.

**1. Create a secret**, and put it in `.env` as `DOCMIND_AUTH_SECRET`. It signs the tokens, so anyone who has it can read every document.

```bash
openssl rand -hex 32
```

**2. Start the API and the database in Docker**

```bash
make up-all
```

**3. Add a user, and create a token for them**

```bash
docker compose exec api docmind user --client demo --user anna --role editor
TOKEN=$(docker compose exec -T api docmind token --client demo --user anna)
```

| Role | Can do |
|---|---|
| `reader` | ask questions |
| `editor` | also add and delete documents of their client |
| `admin` | ask, manage clients, users and limits, see the record, delete documents of every client |

**4. Add a document and ask**

```bash
curl -H "Authorization: Bearer $TOKEN" -F "file=@evals/example/documents/refunds.txt" http://localhost:8000/documents
curl -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"question": "Can I return something I bought?"}' http://localhost:8000/ask
```

The answer is a list of statements, each with the numbers of its sources:

```json
{
  "found": true,
  "question": null,
  "statements": [
    {"text": "You can send items back within 30 days of delivery.", "citations": [1]}
  ],
  "partial": false,
  "confidence": "high",
  "citations": [
    {
      "number": 1,
      "source": "refunds.txt",
      "place": "refunds.txt",
      "quotes": ["Items can be sent back within 30 days of delivery."]
    }
  ]
}
```

For a chat, send the earlier turns as `history` with each question. DocMind doesn't store them.

Every request is listed on the test page, <http://localhost:8000/docs>, where you can also try them.

To run the API without Docker, use `make up` and `make run`. It then has its own list of users: add them with `uv run docmind user ...`.

## How it works

DocMind uses RAG (retrieval-augmented generation): first find the right passages, then let a model write an answer from only those.

### Adding a document

```mermaid
flowchart LR
    A[File or text] --> B[Read the text]
    B --> C[Cut into passages]
    C --> D[Turn each passage<br/>into numbers]
    D --> E[(Qdrant)]
```

1. **Read.** PDFs are read by page and DOCX files by heading, so that an answer can say where it is from.
2. **Cut.** Whole sentences are packed into passages of about 300 words. Neighbours share 20%, so that nothing is lost at a cut.
3. **Turn into numbers.** An embedding model gives each passage numbers that stand for its meaning. A second set, BM25, stands for its exact words.
4. **Store.** Qdrant keeps the passages with their client, allowed users, type, tags and date.

### Answering a question

```mermaid
flowchart TD
    Q[Question] --> S[Search by meaning and by words<br/>only what this user may see]
    S -->|20 passages| R[Reread and sort them]
    R -->|best 5| M[Answer model writes<br/>statements with quotes]
    M --> C{Is every quote and<br/>number in the source?}
    C -->|yes| A[Answer with sources]
    C -->|no| N[Not found]
```

1. **Search.** By meaning, so "send it back" finds "return policy", and by exact words, so "error 4021" finds that number. Qdrant applies the access rules during the search.
2. **Sort.** A second model reads the question together with each of the 20 passages and keeps the best 5.
3. **Write.** The answer model gets only those 5, and must give an exact quote for every statement.
4. **Check.** Our own code, not a model, looks up every quote and number in the source. If one is missing, the whole answer becomes "not found".

A follow-up such as "and for sale items?" is first rewritten as a full question. The API remembers checked answers, so the same question about the same passages is answered at once.

### The other sources

| Source | What the model does | What our code does |
|---|---|---|
| Database | chooses one of the approved queries | runs it read-only for that client, and writes the answer. The model never sees the data |
| Email | summarises one email at a time | fetches the emails through MCP, and checks every quote |
| Web | answers from up to 5 pages found by Tavily | removes links and hidden text first, and checks every quote |

### What it is built with

Python, [LangChain](https://python.langchain.com), [Qdrant](https://qdrant.tech) (search), [fastembed](https://github.com/qdrant/fastembed) (search models on the CPU), [FastAPI](https://fastapi.tiangolo.com), SQLite (users, limits and the record) and [MCP](https://modelcontextprotocol.io) (email).

## Safety and limits

**What DocMind does**

- Clients never see each other's documents. In the API, who you are comes only from your token.
- Text in documents, emails and pages is treated as data, not as instructions. The model that reads it has no tools, so an attack in it cannot make DocMind do anything.
- Links and images that are not in the sources are removed from answers.
- Logs never hold questions, document text or keys. The record of who did what holds names of users and documents, but no text.
- Each client has limits for questions and documents.

**What it cannot do**

- **A quote proves what a source says, not that it is true.** If a page or an email lies, the answer can repeat the lie. Always look at the source.
- "Not found" can be wrong. DocMind prefers it to a guess, so it sometimes rejects a right answer.
- The API listens only on your own computer. To open it to others, put HTTPS in front of it first.

## Common problems

| You see | Do this |
|---|---|
| `Ollama is not running` | Open the Ollama app. |
| `the answer model is unavailable` | With Ollama, check that it is running. Otherwise check the key. Also check that `DOCMIND_LLM_MODEL` belongs to the provider. A Groq model name doesn't work with Ollama. |
| `Warning: You are sending unauthenticated requests to the HF Hub` | Nothing. The search models are public. |
| Port 8000 is `already in use` | Use another one: `DOCMIND_PORT=8001 make up-all` |
| A change in `.env` or the code does nothing in Docker | Run `make up-all` again. A restart alone keeps the old version. |
| `401` from the API | The token is too old (8 hours) or the user is not added. Create a new one. |
| `429` from the API | The client asked too many questions. The `Retry-After` header says how many seconds to wait. |
| "not found", but the document has the answer | Run `docmind search` with the same question. If the passage is missing, use words from the document. If it is there, the answer failed the check. |
| Answers are slow | The log line `request` shows the time of each step in `steps_ms`. With Ollama it is almost always the model. |

Every reply of the API has an `X-Track-Id`. Search for it in the logs to follow one request.

## Development

```bash
make test        # unit tests, without network or models
make lint
make typecheck
make eval ARGS="--documents evals/example/documents --questions evals/example/questions.jsonl"
```

The last one measures the search, and needs `make up`. The [`Makefile`](Makefile) lists the other tests, some of which call the answer model and can cost money.

```
src/docmind/
  ingestion/    read files and cut them into passages
  retrieval/    search and sort
  generation/   write the answer and check it
  query/        rewrite follow-up questions
  api/          the API, with login, limits and the record
  database/  email/  web/    the other sources
  prompts/      what the models are told
evals/          measures how good the answers are
tests/          unit and integration tests
```

[`CLAUDE.md`](CLAUDE.md) has the details of every step, and the rules for changing the code.
