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

The FastAPI service, PostgreSQL/SQLite persistence, tenant API-key authentication, scoped memory API, asynchronous extraction, semantic and hybrid search, optional privacy-conscious Langfuse tracing, and synthetic extraction/retrieval evals are available.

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
    Embedder[Gemini embedding adapter] --> Retrieval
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

Apply the database schema:

```bash
alembic upgrade head
```

If this database already contains memories created before semantic search was added, generate their vectors after upgrading:

```bash
python -m agentic_memory.admin backfill-embeddings
```

This sends existing memory text to the configured embedding provider. New API and worker-created memories are embedded automatically. The command processes bounded batches; after changing embedding models, run it to rebuild the full set before relying on semantic results.

Start the service:

```bash
python -m uvicorn agentic_memory.main:app --reload
```

In a second terminal, with the same virtual environment active, start the extraction worker:

```bash
python -m agentic_memory.worker
```

The API stores episodes and returns an operation ID immediately. The worker reads pending operations, asks the configured LLM to extract memories, generates an embedding for each saved memory, and stores both together. Keep both processes running while trying episode ingestion.

Every data API request requires a tenant API key. After applying migrations, create a local key:

```bash
python -m agentic_memory.admin create-api-key --tenant-id local --name local-development
```

The command prints the bearer key once. Store it in a local secret store and send it as `Authorization: Bearer <key>`; the service database stores only its SHA-256 hash. Revoke a key with `python -m agentic_memory.admin revoke-api-key --prefix <printed-prefix>`.

Open [the health endpoint](http://127.0.0.1:8000/health) to confirm the service is running, [the readiness endpoint](http://127.0.0.1:8000/ready) to check storage connectivity, or explore the generated [interactive API page](http://127.0.0.1:8000/docs).

<details>
<summary>Try saving, extracting, and searching a memory</summary>

Submit a source event. This example is synthetic; the raw event is sent to the configured LLM provider for extraction.

```bash
curl -X POST http://127.0.0.1:8000/v1/episodes \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer <your-api-key>' \
  -d '{"scope":{"user_id":"user-123"},"source":"conversation","content":"I prefer Python for backend services. I usually use FastAPI."}'
```

The response includes an `operation_id`. Poll it with `GET /v1/operations/{operation_id}` in the interactive API docs. After it reports `succeeded`, search for the extracted memories below.

You can still create a memory directly:

```bash
curl -X POST http://127.0.0.1:8000/v1/memories \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer <your-api-key>' \
  -d '{"scope":{"user_id":"user-123"},"memory_type":"semantic","content":"The user prefers Python for backend services."}'
```

Search within that user's scope. Search mode can be `hybrid` (the default), `semantic`, or `lexical`. Semantic search compares embedding vectors so related wording can match; lexical search is useful for exact names and identifiers. Hybrid search combines both rankings.

```bash
curl -X POST http://127.0.0.1:8000/v1/memories/search \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer <your-api-key>' \
  -d '{"scope":{"user_id":"user-123"},"query":"Python backend preferences","mode":"hybrid"}'
```

The service uses Gemini `gemini-embedding-001` by default, independently of the LLM selected for memory extraction. `GEMINI_API_KEY` is required to create memories and to use semantic or hybrid search. Saved memory text and search queries are sent to Google's embedding API; review its data-use terms before using private content. Lexical search does not call the embedding API, but new memories still receive vectors during creation. Search `score` is mode-specific: term overlap for lexical, cosine similarity for semantic, and reciprocal-rank fusion for hybrid.

The local setup uses a tenant API key created by the admin CLI. The compose file binds the API to localhost; TLS termination, production secret management, backups, and public ingress controls must be configured for a real deployment.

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
| `DELETE` | `/v1/episodes/{episode_id}` | Delete an episode and its linked derived data within scope | Available |
| `POST` | `/v1/memories` | Create a scoped, typed memory | Available |
| `POST` | `/v1/memories/search` | Hybrid by default; lexical or semantic mode is selectable | Available |
| `GET` | `/v1/memories/{memory_id}` | Get a memory within its scope | Available |
| `DELETE` | `/v1/memories/{memory_id}` | Delete a memory within its scope | Available |
| `GET` | `/v1/operations/{id}` | Check asynchronous extraction status | Available |
| `GET` | `/v1/operations` | List extraction operations with tenant-scoped cursor pagination | Available |
| `DELETE` | `/v1/operations/{id}` | Cancel an operation that is still pending | Available |

## Metrics dashboard

The API exposes Prometheus-formatted service metrics at `GET /metrics`; the worker exposes its own internal scrape endpoint on port `8001`. Prometheus collects those measurements; Grafana displays them as charts and evaluates alert rules. They solve different jobs: `/metrics` is a machine-readable monitoring endpoint, while Grafana is the human-facing dashboard. The bundled local dashboard shows API request volume, HTTP status rates, p50/p95 latency and readiness, plus pending/running extraction queue depth, failed operation count, worker outcomes, extraction duration, and the number of firing alerts. Metric labels use route templates and never include tenant or user identifiers.

To start the local stack, add a long random `GRAFANA_ADMIN_PASSWORD` to `.env`, then run `docker compose up --build`. Open [Grafana](http://127.0.0.1:3000) and sign in with the configured admin user/password. Prometheus is available at [127.0.0.1:9090](http://127.0.0.1:9090). Both ports are bound to localhost. The dashboard and alert rules are provisioned from `monitoring/`; they are a local starting point, not a configured notification destination. `/metrics` itself is not application-authenticated, so keep it behind a trusted network or protect it at the ingress before exposing the API publicly. See [metrics and alert design](docs/architecture.md#metrics-and-alerts).

## Configuration

Set `DATABASE_URL` to override the local SQLite database. For PostgreSQL, use a URL such as `postgresql+psycopg://user:password@localhost:5432/agentic_memory`. Copy `.env.example` to `.env` for local-only settings; `.env` is ignored by Git. `MEMORY_LLM_PROVIDER` and `MEMORY_LLM_MODEL` control extraction. `MEMORY_EMBEDDING_PROVIDER`, `MEMORY_EMBEDDING_MODEL`, and `MEMORY_EMBEDDING_DIMENSIONS` control vector creation; the current schema fixes dimensions at 768, and changing model requires re-embedding records. `GEMINI_API_KEY` is used for the current embedding adapter even when OpenRouter is selected for extraction. Optional Langfuse tracing starts when both Langfuse keys are configured. Raw episode text, memory contents, and search queries are not exported to Langfuse. Review Google's data-use terms before sending private memory content for embedding. See [the HLD](docs/architecture.md) for deployment requirements.

Episode submissions may include an `Idempotency-Key` header to safely retry one event; reusing a key for different content returns `409`. `MEMORY_EPISODE_RETENTION_DAYS=0` keeps episodes until manual deletion; a positive value sets the default expiry for submissions that do not specify `expires_at`. Schedule `python -m agentic_memory.admin purge-expired-episodes` to permanently remove expired episodes and their derived memories. The API applies a per-process limit of `MEMORY_RATE_LIMIT_PER_MINUTE` requests per minute (default 120) to data routes. This is only a local/single-process guard; use shared gateway limits for multiple replicas.

Operations can be listed with `GET /v1/operations?limit=50` and the returned `next_cursor`. A pending operation can be cancelled with `DELETE /v1/operations/{id}`. Cancellation cannot interrupt an extraction that the worker has already started; those requests return `409`.

For tenant-specific extraction models, an operator can provision a profile after applying migrations:

```bash
# Put this value in the worker's secret environment (for local Compose, .env).
TENANT_GEMINI_ACME=replace-with-the-tenant-key

python -m agentic_memory.admin set-llm-profile \
  --tenant-id acme \
  --provider google \
  --model gemini-3.5-flash-lite \
  --credential-env-name TENANT_GEMINI_ACME
```

The database stores the provider, model, and environment-variable name, never the key itself. The worker resolves the profile using the tenant ID from the authenticated API key. OpenRouter secret references must start with `TENANT_OPENROUTER_`. Remove a profile with `delete-llm-profile`; episodes without a profile use the service-wide environment configuration. The environment-reference resolver is intended for a single deployment whose operator provisions worker secrets. Production deployments should replace it with their managed secret manager before allowing customers to administer credentials.

## Model evaluations

The 26-case synthetic extraction eval set checks memory types, multiple facts, episodic and procedural memories, updated preferences, one-time instructions, unsupported inferences, duplicates, prompt injection, and synthetic secret leakage. Run it from the repository root:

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

The 12-case retrieval eval set checks semantic ranking against paraphrases and hard negatives. It measures hit rate at 3, mean reciprocal rank, and precision at 3:

```bash
python -m evals.run_memory_retrieval --confirm-model-calls
```

This sends only synthetic queries and memories to the configured Google embedding model. Reports are written under ignored `.local/evaluations/`.

## Containerized PostgreSQL deployment

The Compose setup runs pgvector/PostgreSQL, a one-shot migration, the API, and one worker in separate containers. It is a deployment reference; add a managed secret store, TLS ingress, backups, and alerting before serving public traffic.

```bash
cp -n .env.example .env
```

Set the LLM provider/model/key and set `POSTGRES_PASSWORD` to a random URL-safe value. Then start the services and provision a tenant API key:

```bash
docker compose up --build -d
docker compose run --rm api python -m agentic_memory.admin create-api-key --tenant-id local --name local-development
```

The command prints the API key once. The API is bound to `127.0.0.1:8000`; the database is not published on a host port. `docker compose logs -f api worker` follows service logs. Langfuse tracing remains disabled until both Langfuse keys are configured.

## Roadmap

- [x] Repository scaffold and FastAPI health endpoint
- [x] Memory and episode data model with persistence
- [x] Scoped memory create/get/delete API and lexical search
- [x] Episode ingestion, durable extraction operation, and Gemini/OpenRouter provider adapters
- [x] Tenant API-key authentication and worker retry/lease recovery
- [x] Optional Langfuse tracing without raw episode or memory content
- [x] 26-case synthetic extraction eval set
- [x] 12-case synthetic semantic-retrieval eval set
- [x] Operator-managed tenant provider/model profiles with external secret references
- [ ] Managed secret-manager integration and customer self-service profile controls
- [x] Semantic embeddings and lexical/semantic hybrid memory retrieval
- [ ] Tenant-specific embedding profiles and zero-downtime model migrations
- [x] Episode retention/deletion, idempotency, and local per-process rate limiting
- [x] Cursor-paginated operation listing and pending-operation cancellation
- [x] Prometheus metrics, Grafana dashboard, and baseline alert rules
- [ ] Shared rate limiting, backup/restore, managed secrets, TLS ingress, alert delivery, and production deployment validation

## License

No license has been selected yet.
