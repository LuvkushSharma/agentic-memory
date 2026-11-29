<div align="center">

# Agentic Memory

**Reusable memory infrastructure for AI agents and applications.**

Capture events, maintain durable memories, and retrieve relevant context through a versioned API.

[Architecture](docs/architecture.md) · [API docs](http://127.0.0.1:8000/docs) · [Issues](https://github.com/LuvkushSharma/agentic-memory/issues)

</div>

---

## Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Memory model](#memory-model)
- [Quick start](#quick-start)
- [API](#api)
- [Configuration](#configuration)
- [Model evaluations](#model-evaluations)
- [Tests](#tests)
- [Roadmap](#roadmap)

## Overview

Agentic Memory is a standalone service that applications can call to preserve useful information across interactions. It keeps event history separate from reusable memories and links derived memories to their source, so callers can retrieve relevant context and understand where it came from.

The service is designed to be consumed by independent applications, including a future agent runtime. Its API and storage layers are separate from any specific agent framework or model provider.

### Current status

The FastAPI service, database configuration, typed persistence schema, migrations, health/readiness checks, scoped memory API, episode ingestion, configurable extraction worker, and an opt-in synthetic extraction eval set are available. Memory search currently uses lexical matching.

## Architecture

```mermaid
flowchart LR
    Client[Agent or application] -->|REST / JSON| API[FastAPI service]
    API --> Core[Memory domain]
    Core --> Episodes[(Episodes)]
    Core --> Memories[(Typed memories)]
    Episodes -->|source and provenance| Memories
    Core --> Retrieval[Scoped retrieval]
    Retrieval -->|ranked memories| API
    API --> Client
    Extractor[Configured Gemini or OpenRouter extractor] -. extraction worker .-> Core
    Embedder[Pluggable embedding model] -. planned .-> Retrieval
```

The complete design, data lifecycle, API contract, and implementation decisions are in the [High-Level Design](docs/architecture.md).

## Memory model

| Type | Purpose | Example |
| --- | --- | --- |
| **Episodic** | A specific event, decision, attempt, or outcome with its time and source | “The CSV import failed because the date column was malformed.” |
| **Semantic** | A reusable fact, relationship, or preference | “The user prefers Python.” |
| **Procedural** | A reusable method for completing a task | “Validate the date format before importing the CSV.” |

Working context for the current task remains with the agent runtime. These categories describe memory purpose; they do not require separate databases.

## Quick start

### Requirements

- Python 3.12 or newer
- `pip`

The project uses SQLite for local development. PostgreSQL with `pgvector` is the target for deployed environments. Install the optional driver with `python -m pip install -e '.[postgres]'` when using PostgreSQL.

### Install and run

```bash
python3.15 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
cp -n .env.example .env
```

Add your chosen provider's API key to `.env`. The checked-in example contains no credentials.

Apply the database schema, then start the service:

```bash
alembic upgrade head
python -m uvicorn agentic_memory.main:app --reload
```

In a second terminal, with the same virtual environment active, start the extraction worker:

```bash
python -m agentic_memory.worker
```

The API stores episodes and returns an operation ID immediately. The worker reads pending operations, asks the configured provider to extract memories, and stores the results. Keep both processes running while trying episode ingestion.

Open [the health endpoint](http://127.0.0.1:8000/health) to confirm the service is running, [the readiness endpoint](http://127.0.0.1:8000/ready) to check storage connectivity, or explore the generated [interactive API page](http://127.0.0.1:8000/docs).

<details>
<summary>Try saving, extracting, and searching a memory</summary>

Submit a source event. This example is synthetic; the raw event is sent to the configured LLM provider for extraction.

```bash
curl -X POST http://127.0.0.1:8000/v1/episodes \
  -H 'Content-Type: application/json' \
  -d '{"scope":{"user_id":"user-123"},"source":"conversation","content":"I prefer Python for backend services. I usually use FastAPI."}'
```

The response includes an `operation_id`. Poll it with `GET /v1/operations/{operation_id}` in the interactive API docs. After it reports `succeeded`, search for the extracted memories below.

You can still create a memory directly:

```bash
curl -X POST http://127.0.0.1:8000/v1/memories \
  -H 'Content-Type: application/json' \
  -d '{"scope":{"user_id":"user-123"},"memory_type":"semantic","content":"The user prefers Python for backend services."}'
```

Search within that user's scope. The current lexical search matches words in the query against saved content; it does not yet understand synonyms or meaning.

```bash
curl -X POST http://127.0.0.1:8000/v1/memories/search \
  -H 'Content-Type: application/json' \
  -d '{"scope":{"user_id":"user-123"},"query":"Python backend preferences"}'
```

The current local-development API uses a single `local` tenant. Add tenant authentication before exposing it to other users or networks.

</details>

<details>
<summary>Use another supported Python version</summary>

Replace `python3.15` with the versioned interpreter you have installed, for example `python3.12` or `python3.14`.

</details>

## API

FastAPI publishes an OpenAPI schema and interactive Swagger UI at `/docs` while the service is running.

| Method | Path | Purpose | Status |
| --- | --- | --- | --- |
| `GET` | `/health` | Liveness check | Available |
| `GET` | `/ready` | Storage connectivity check | Available |
| `POST` | `/v1/episodes` | Record an event and enqueue memory extraction | Available |
| `POST` | `/v1/memories` | Create a scoped, typed memory | Available |
| `POST` | `/v1/memories/search` | Search scoped memories with lexical matching | Available |
| `GET` | `/v1/memories/{memory_id}` | Get a memory within its scope | Available |
| `DELETE` | `/v1/memories/{memory_id}` | Delete a memory within its scope | Available |
| `GET` | `/v1/operations/{id}` | Check asynchronous extraction status | Available |

## Configuration

Set `DATABASE_URL` to override the local SQLite database. For PostgreSQL, use a URL such as `postgresql+psycopg://user:password@localhost:5432/agentic_memory`. Copy `.env.example` to `.env` for local-only settings; `.env` is ignored by Git. `MEMORY_LLM_PROVIDER` selects `google` or `openrouter`, and `MEMORY_LLM_MODEL` selects that provider's model. Set the corresponding API key variable. Changing these values switches extraction providers without changing the API. Do not send private conversation data to an external provider until you have reviewed its data-use terms. See [the HLD](docs/architecture.md) for future per-tenant configuration.

## Model evaluations

The synthetic extraction eval set checks memory type, expected facts, extractions from one-time conversation, duplicate outputs, and synthetic secret leakage. Run it from the repository root:

```bash
python -m evals.run_memory_extraction --confirm-model-calls --limit 3
```

The confirmation flag is required because each case sends its event text to the configured provider. Remove `--limit 3` to run the full dataset. Each case starts one model call; provider SDKs may retry transient failures. A provider error stops the run; cases without a model response are reported as unscored, not as extraction-quality failures. Reports go under `.local/evaluations/` and remain out of Git. Scoring is deterministic phrase matching against expected results; it is a useful regression signal, not a substitute for reviewing paraphrases or adding new cases. See [the evaluation design](docs/architecture.md#memory-extraction-evaluations).

## Tests

Install the development dependencies and run the API and unit test suite:

```bash
python -m pip install -e '.[dev]'
python -m pytest
```

Tests use an isolated in-memory SQLite database and mocked model responses. They do not call Gemini or OpenRouter.

## Roadmap

- [x] Repository scaffold and FastAPI health endpoint
- [x] Memory and episode data model with persistence
- [x] Scoped memory create/get/delete API and lexical search
- [x] Episode ingestion, durable extraction operation, and Gemini/OpenRouter provider adapters
- [ ] Provider-profile management and protected per-tenant credentials
- [ ] Hybrid retrieval with embeddings and metadata filters
- [ ] Authentication, observability, and deployment guidance

## License

No license has been selected yet.
