# helpdesk_rag_chatbot

A RAG chatbot for the IT and HR helpdesk of Corvane Logistics Software, a
fictional company. Its documents live in `data/docs/` (see
[Document corpus](#document-corpus)).

## Run it locally

You need [Docker](https://docs.docker.com/get-docker/) and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
cp .env.example .env      # then fill in real values
docker compose up -d      # starts app-db (port 5433) and the Langfuse stack
docker compose ps         # wait until every service is healthy
uv sync                   # creates .venv and installs dependencies from uv.lock
uv run ruff check .       # lint
uv run ruff format --check .  # formatting (CI runs both ruff checks)
uv run pytest             # run the tests
```

The Langfuse UI opens at http://localhost:3000.

The corpus index lives in [Pinecone](https://www.pinecone.io/) (free Starter
plan is enough). Put your key in `.env` as `PINECONE_API_KEY`; `uv run pytest`
never calls Pinecone, so the tests run without it being reachable.

To stop the stack, run `docker compose down`. Don't add `-v` unless you want to
delete **all** data, including `app-db` (see [ADR 0001](docs/adr/0001-separate-app-database.md)).

### Start the API

```bash
uv run uvicorn helpdesk_rag_chatbot.main:create_app --factory --reload
```

The API needs `app-db` running. At startup it opens a connection pool and creates
the `chat_history` and `sessions` tables if they're missing. If `app-db` can't be
reached, startup stops after about 5 seconds with `PoolTimeout` (see
[ADR 0004](docs/adr/0004-postgres-chat-history.md)).

Open http://127.0.0.1:8000/docs to try the endpoints:

- `GET /health` returns `{"status": "ok"}`.
- `POST /chat` takes `user_id` and `session_id` (both UUID7) and a `message`
  (1 to 1000 characters), and returns an `answer`, its `sources` and a
  `request_id` (see [Answers and citations](#answers-and-citations)). To get a
  UUID7, run `uv run python -c "import uuid; print(uuid.uuid7())"`.
  An optional `image` (`{"media_type": "image/png", "data": "<base64>"}`) adds a
  screenshot: PNG, JPEG or WebP, raw base64 without a `data:` prefix, at most
  5 MB, otherwise `422`. The image goes to the model with the question but is
  not stored; history keeps the text plus an `[image: <type>]` marker (see
  [ADR 0008](docs/adr/0008-images-not-stored.md)).
- `GET /sessions?user_id=<uuid7>` lists that user's sessions (`session_id`,
  `title`, `created_at`, `updated_at`), most recently used first, at most 50.
  A user with no sessions gets `[]`.
- `GET /sessions/{session_id}/messages?user_id=<uuid7>` returns that session's
  messages, oldest first, as `[{"role": "user" | "assistant", "content": ...}]`.
  A session that doesn't exist or belongs to another user gives `404`.
- `DELETE /sessions/{session_id}?user_id=<uuid7>` deletes the session and all
  its messages, and returns `204`.

### Chat UI

A Streamlit chat window: chat with an optional screenshot, list, reopen and
delete chats, and switch between two demo users. Install the `ui` extra once,
then run it from the repo root (so Streamlit finds `.streamlit/config.toml`):

```bash
uv sync --extra ui
uv run streamlit run src/helpdesk_rag_chatbot/ui/app.py
```

It opens at http://localhost:8501. For now it runs on demo data kept in memory
(`DemoBackend`), so it doesn't need the API; a grey "Demo data" badge says so.
Type "simulate error" to see how errors look. The page only talks to a
`ChatBackend` (`ui/backend.py`), never to the API code directly.

Change the look and wording without touching code:

| To change | Edit |
|---|---|
| Colours, corner radius, fonts, light and dark mode | `.streamlit/config.toml` |
| Name, tagline, placeholder, starter questions, demo users | `ui.toml` |

The demo users are not a login: like the API, the UI trusts the `user_id` it
sends.

### Sessions and ownership

There is no endpoint to create a session. The client makes a new UUID7, and the
first `POST /chat` with it claims the session for that `user_id`; the first 80
characters of the message become its title. After that, only the same user can
chat in, list or delete it. Another user gets `404` with
`{"detail": "Session not found.", "request_id": ...}`, the same answer as for a
session that doesn't exist, so session IDs can't be probed. See
[ADR 0006](docs/adr/0006-session-ownership.md).

`user_id` is not authentication yet: the API trusts whatever the client sends.

### Long chats and the history budget

Every message of a session stays in `app-db`, but `POST /chat` doesn't send all
of them to the model. Before each call it keeps only the newest earlier turns that
fit in `HISTORY_MAX_TOKENS` (default `2000`) and leaves out the oldest ones. The
system prompt and the new question are always sent and don't count against the
budget. Tokens are estimated at about 4 characters each, so the budget is
approximate.

A smaller budget makes each call cheaper and faster, but the model forgets earlier
turns sooner. `0` or a negative value stops the app at startup. Each Langfuse
trace shows `history_messages_total` and `history_messages_sent` in its metadata,
so you can see how much was left out.

The history shares one budget with the retrieved document chunks,
`CONTEXT_MAX_TOKENS` (default `3000`). Chunks are fitted first; history gets
what is left, at most `HISTORY_MAX_TOKENS`. Traces also show `chunks_retrieved`,
`chunks_sent`, `context_tokens` and `history_budget`.

### See traces in Langfuse

Tracing is off by default. To send every `/chat` call to Langfuse, set
`LANGFUSE_ENABLED=true` in `.env`, along with the Langfuse keys from the UI
(Settings > API keys), then restart the API. Each call shows up as one trace
named `chat`, grouped by user and session, with the `request_id` in its metadata.
Tests and CI leave tracing off, so they never need Langfuse running.

### Prompt management

With tracing on, the API loads its system prompt from Langfuse instead of the
code: the version of the `helpdesk-system` text prompt that carries the label in
`PROMPT_LABEL` (default `production`). Each generation in the trace links to
that prompt version, and the prompt's *Linked Generations* tab lists the calls
that used it. With tracing off, the API uses `SYSTEM_PROMPT` from
`services/prompts.py` and never contacts Langfuse.

The prompt is fetched once, at startup. To change it, create a new version in
Langfuse, move the label to it, then restart the API. If Langfuse can't be
reached at startup, the API starts with the local prompt, logs
`langfuse prompt unavailable, using local fallback`, and its generations are not
linked to any version.

To upload the local prompt as a new version (for example the first one, or
after editing `SYSTEM_PROMPT`):

```bash
uv run python -m helpdesk_rag_chatbot.push_prompt --label production --message "Initial prompt"
# 1
```

It prints the new version number. `--label` can be repeated; without it the new
version gets no label, so the API keeps using the current one. Don't use
`latest`: Langfuse moves that label to the newest version by itself.

The answer eval always fetches the version labelled `PROMPT_LABEL` from
Langfuse, even with tracing off, so `PROMPT_LABEL=candidate` really scores the
candidate. It stores `prompt_label` and `prompt_version` in its run metadata;
`prompt_version` is `fallback` only if Langfuse couldn't be reached and the
local prompt was scored instead.

### Logs and request IDs

The API writes one JSON object per log line to the terminal. Set the level with
`LOG_LEVEL` in `.env`: one of `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL`,
in uppercase (default `INFO`). Any other value stops the app at startup.

Every request gets a `request_id` (UUID7). It is returned in the `X-Request-ID`
response header and in the response body, and it is added to every log line
written during that request and to the Langfuse trace. To follow one request,
search the logs for its ID.

If the LLM gateway can't be reached, times out or rate-limits the call, `POST /chat`
returns `503` with `{"detail": ..., "request_id": ...}`, so the client can retry
later. The same happens when every database connection stays busy for the pool's
wait time (`PoolTimeout`), because the service is overloaded rather than broken.
Any other unexpected error returns `500` in the same shape.

### Check the LLM gateway

`uv run pytest` never calls a real LLM. To check that your `.env` reaches the
LiteLLM gateway, send one test message:

```bash
uv run python scripts/ping_llm.py
```

It prints the gateway, model, latency, reply and token usage, then `OK`. It
prints `FAILED: ...` and exits with code 1 if the call fails. The app talks to
the gateway through `ChatOpenAI` (see [ADR 0002](docs/adr/0002-llm-client.md)).

### Integration tests (real Postgres)

`uv run pytest` needs no database. The tests marked `integration` talk to a real
`app-db` and are skipped unless `TEST_APP_DB_URL` is set:

```bash
docker compose up -d app-db
TEST_APP_DB_URL=postgresql://helpdesk:<password>@127.0.0.1:5433/helpdesk \
  uv run pytest -m integration
```

- Use the password from your `.env`. `TEST_APP_DB_URL` is read from the process
  environment, not from `.env`, so export it in the shell (some editors' terminals
  inject `.env` variables for you).
- Each test uses new UUID7 user and session IDs and deletes its own rows
  afterwards, so it's safe to run against your local `app-db`.
- CI runs these tests against a `postgres:17` service container (see
  `.github/workflows/ci.yml`), and `tests/conftest.py` stops the run with exit
  code 4 if `TEST_APP_DB_URL` is missing there, so CI can't pass with them
  skipped. To run only the unit tests locally, use `uv run pytest -m "not integration"`.
- On Windows, psycopg's async mode doesn't work with the default Proactor event
  loop. The roundtrip script below switches to a `SelectorEventLoop`, but the
  integration tests don't yet, so run them on macOS, Linux or WSL.

To check the chat history by hand, run `uv run python scripts/chat_history_roundtrip.py`.
It uses `APP_DB_URL` from `.env`, saves two messages for a new session, reads them
back, prints them, then prints `OK`. Pass a session ID as the first argument to
reuse a session. Unlike the tests, it leaves its rows in the table so you can
look at them with `psql`.

For the branch flow and pre-commit setup, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Document corpus

`data/docs/` holds the documents the bot answers from: 17 documents for 15
`doc_id`s (14 Markdown, 2 PDF, 1 Excel). They were AI-generated for this
project; the company, people and `example.com` addresses are made up.

Every document carries the same metadata: `doc_id`, `title`, `version`,
`valid_from`, `status` (`current` or `superseded`) and `area` (`IT`, `HR` or
`General`); old versions also have `valid_to`. A Markdown file keeps it in YAML
front matter. A PDF or Excel file can't, so it gets a sidecar with the same name
and `.meta.yaml` (plus `file`, the document's name):

| Document | Metadata in |
|---|---|
| `it-vpn-guide.v1.0.md` | its front matter |
| `hr-leave-policy.v1.0.pdf` | `hr-leave-policy.v1.0.meta.yaml` |

Files are named `{doc_id}.v{version}.{ext}`. Two documents,
`it-password-mfa-policy` and `hr-remote-work-policy`, ship an old and a current
version whose facts disagree, so retrieval can be tested on keeping only the
current one. Some topics (parking, the canteen) are left out on purpose to test
"I don't know".

To add a document, follow the same naming and metadata, then run
`uv run pytest tests/test_corpus.py`: it checks the metadata, the file names
and that each `doc_id` has exactly one current version. The eval questions are
in `evals/questions.yaml`.

### Loading the corpus

`helpdesk_rag_chatbot.ingestion` turns the corpus into LangChain `Document`s,
one per file.

```bash
uv run python -c "from pathlib import Path; from helpdesk_rag_chatbot.ingestion.loaders import load_corpus; print(len(load_corpus(Path('data/docs'))))"
# 17
```

- The reader is picked by suffix: `.md` (body without front matter), `.pdf`
  (`pypdf`, running header and `Page N` lines removed), `.xlsx` (`openpyxl`,
  one `## <sheet>` section per sheet, rows as `Header: value | Header: value`).
- Every text goes through `clean_text`: Unicode NFKC, `\n` line endings,
  stripped lines, at most one blank line in a row.
- `Document.id` is `{doc_id}@{version}`. The metadata is the front matter or
  sidecar (without `file`) plus `source` (the file name) and `file_type`.

### Splitting and indexing

`chunk_documents` (in `helpdesk_rag_chatbot.splitters`) splits the documents
with the splitter named in `SPLITTER` (default `recursive`), using `CHUNK_SIZE`
(default `800` characters) and `CHUNK_OVERLAP` (default `100`). With the
defaults the corpus gives 150 chunks. Each chunk keeps its parent's metadata
plus `parent_id`, `chunk_index`, `splitter` and `start_index`.

`helpdesk_rag_chatbot.adapters.vectorstore` embeds the chunks through the
LiteLLM gateway and upserts them into one Pinecone index, in a namespace named
after the splitter, so each splitter's chunks stay separate (see
[ADR 0009](docs/adr/0009-vector-store.md)).

| Setting | Default | Meaning |
|---|---|---|
| `PINECONE_API_KEY` | required | key of your Pinecone project |
| `PINECONE_INDEX` | `helpdesk-corpus` | index name; `ensure_index` creates it if missing (cosine, AWS `us-east-1`) |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | embedding model name on the gateway |
| `EMBEDDING_DIMENSIONS` | `1536` | vector size; must match the model |

- Each vector ID is `{parent_id}#{chunk_index}#{hash}`, where the hash comes
  from the chunk's text. Indexing the same chunks again overwrites them, so the
  count stays at 150.
- The index's dimension is fixed when it is created. If you change
  `EMBEDDING_MODEL` to one with another size, delete the index in the Pinecone
  console first.
- The code only uses LangChain's `VectorStore` interface, so the tests use an
  in-memory store and never call Pinecone or the gateway.

### Ingest the corpus

One command loads `data/docs`, splits it, empties the splitter's namespace and
indexes the new chunks. It needs `.env` with `PINECONE_API_KEY` and a reachable
LiteLLM gateway, and creates the index if it is missing.

```bash
uv run python -m helpdesk_rag_chatbot.ingest
# {"logger": "helpdesk_rag_chatbot.ingest", ..., "message": "ingest done",
#  "splitter": "recursive", "documents": 17, "chunks": 150, "deleted": 0, "indexed": 150}
```

| Flag | Default | Meaning |
|---|---|---|
| `--splitter` | `SPLITTER` | splitter to use, which is also the namespace rebuilt |
| `--chunk-size` | `CHUNK_SIZE` | maximum chunk length in characters |
| `--chunk-overlap` | `CHUNK_OVERLAP` | characters shared between neighbouring chunks |

A flag overrides the matching setting for this run only. Other splitters'
namespaces are not touched, and running again with the same settings gives
the same vectors. The counts are logged as one JSON line, like the API's logs,
so scripts can parse them.

### Retrieval

`get_retriever` (in `helpdesk_rag_chatbot.adapters.vectorstore`) returns the
chunks most similar to a question, from the splitter's namespace. It only
returns chunks whose `status` is `current` (`CURRENT_ONLY_FILTER`), so a
superseded version never reaches the answer. Chunks whose relevance score is
below `RETRIEVAL_MIN_SCORE` are dropped too, so an off-topic question can get
no chunks at all; the model then sees `(none)` as its sources and says the
documents don't cover it (see
[ADR 0011](docs/adr/0011-relevance-threshold.md)). A follow-up question like
"and in Lisbon?" is first rewritten into a standalone question from the recent
history, so the retriever searches for what the user means (see
[ADR 0012](docs/adr/0012-rewrite-follow-up-questions.md)).

| Setting | Default | Meaning |
|---|---|---|
| `RETRIEVAL_K` | `4` | chunks returned per question; must be > 0 |
| `CONTEXT_MAX_TOKENS` | `3000` | shared token budget for the chunks and the history; must be > 0 |
| `RETRIEVAL_MIN_SCORE` | `0.65` | lowest relevance score a chunk needs to be used, from 0 to 1. Pinecone's relevance score is `(cosine + 1) / 2`, so it is higher than the raw similarity |

### Answers and citations

`POST /chat` numbers the retrieved chunks `[1]..[n]` in the prompt, and the
model cites them inline: "You can work abroad 20 days a year [1]." `sources`
lists only the documents the answer cites, once each, with `doc_id`, `title`,
`version` and `numbers` (the `[n]` markers that point to it). A question the
documents don't cover, or an off-topic one, gets `"sources": []`. A message the
provider's content filter blocks gets a short refusal instead of an error (see
[ADR 0010](docs/adr/0010-rag-context-and-citations.md)).

## Evals

### Eval dataset

`evals/questions.yaml` holds the 40 eval questions: the question, a reference
answer, and the sources a correct answer cites (`doc_id`, `version`,
`section`; `[]` when the docs don't cover it and the bot should abstain). It is
the source of truth: edit the YAML, never the items in the Langfuse UI.
`tests/test_eval_dataset.py` checks it against the corpus, so a source that
names a superseded version or a section that doesn't exist fails the tests.

Upload it to Langfuse (needs the `LANGFUSE_*` keys, even with
`LANGFUSE_ENABLED=false`):

```bash
uv run python -m helpdesk_rag_chatbot.evals.upload
# {"logger": "__main__", ..., "message": "eval dataset uploaded", "tune": 25, "holdout": 15}
```

| Dataset | Items | Use |
|---|---|---|
| `helpdesk-qa-tune` | 25 | run as often as needed while developing |
| `helpdesk-qa-holdout` | 15 | run once, at the end of a phase; never tune against it |

Running it again is safe: item ids are stable (`Q06` → `helpdesk-qa-q06`), so
Langfuse updates items instead of adding copies. A question deleted from the
YAML stays in Langfuse; archive it in the UI.

### Retrieval metrics

Scores the retriever on its own, with no LLM call, so a bad answer can be
traced to "wrong chunks" or "right chunks, bad answer". The command runs the
retriever exactly as the app builds it (splitter namespace, `RETRIEVAL_K`,
`RETRIEVAL_MIN_SCORE`, current-only filter) on every `helpdesk-qa-tune` item
and records a Langfuse experiment run, with those settings in its metadata so
runs can be compared side by side. It never touches the holdout dataset.

```bash
uv run python -m helpdesk_rag_chatbot.evals.run_retrieval
RETRIEVAL_MIN_SCORE=0 uv run python -m helpdesk_rag_chatbot.evals.run_retrieval  # threshold off
```

A retrieved chunk counts as relevant when its `(doc_id, version)` is one of
the item's expected sources. Several chunks of one document count once.

| Run score | Items | Meaning |
|---|---|---|
| `hit_rate` | answerable | share of questions with at least one expected doc in the top k |
| `mrr` | answerable | mean of 1 / rank of the first relevant chunk (0 when none) |
| `doc_recall` | answerable | mean share of expected docs found; shows multi-doc questions finding only one doc |
| `abstain_empty_rate` | unanswerable | share of questions that got no chunks at all (the threshold stopped them) |

Unanswerable items have no relevant document, so hit rate, MRR and recall are
undefined for them; scoring them as 0 or 1 would bend those averages. They are
scored only on whether retrieval came back empty. Whether the answer abstains
is measured on the answers, not here.

Matching is per document, not per section, because chunks don't carry their
section yet. A chunk from the right document but the wrong section still
counts as a hit, so these scores are an upper bound.

### Answer metrics

Scores the full answer: retrieval, the model and its citations. The command
builds the chat service exactly as the app does (model, token budgets,
retriever settings) and asks each `helpdesk-qa-tune` question once, with an
empty history so the question is not rewritten. It records a Langfuse
experiment run with the model, judge model, retriever settings and prompt
version in its metadata. It calls the chat model once per question and the judge once per
citation, so a run costs tokens. It never touches the holdout dataset.

```bash
uv run python -m helpdesk_rag_chatbot.evals.run_answers
```

An answer counts as abstained when it cites no sources.

| Run score | Items | Meaning |
|---|---|---|
| `abstain_rate` | unanswerable | share of questions the bot declined, as it should |
| `false_abstain_rate` | answerable | share of questions the bot declined although the docs cover them |
| `citation_coverage` | answerable | mean share of expected docs the answer cites |
| `citation_precision` | answerable, citing | mean share of `[n]` citations whose chunk supports at least part of the sentence and contradicts none of it |
| `current_version_rate` | answerable, citing | mean share of cited chunks that are the current version |

Coverage and precision catch different mistakes: citing an extra, unrelated
chunk lowers precision but not coverage, and leaving out an expected doc
lowers coverage but not precision. Answers that cite nothing have no
precision or version score, so they don't bend those averages; the miss
shows up in `false_abstain_rate` and `citation_coverage` instead.

**What the judge sees.** Each answer is split into sentences, and every
`[n]` marker becomes one `(sentence, chunk n)` pair. The judge gets only that
sentence, with its markers stripped, and the text of chunk `n` as it was sent
to the model. It never sees the question, the other sentences or the reference
answer, so it rates support, not correctness. It returns `supported`
(true/false) and a one-sentence `reason`. A marker pointing past the last chunk
sent counts as unsupported without a judge call. The judge uses
`EVAL_JUDGE_MODEL` at temperature 0, or `LITELLM_MODEL` when that is unset.
A different model from the one being scored makes the judge less likely to
share its blind spots.

A citation counts when its chunk supports part of the sentence, because a
sentence citing `[1][2]` often takes one fact from each; requiring every chunk
to support the whole sentence would penalise correct multi-source citations.
This follows the ALCE definition of citation precision ("is this citation
relevant?"). Whether the whole sentence is supported by all its citations
together (citation recall, or faithfulness) is a different metric and is not
measured yet.
