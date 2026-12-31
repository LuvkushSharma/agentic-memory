<div align="center">

# Agentic Memory — Long-Term Memory API for AI Agents

![Agentic Memory architecture: capture episodes, extract memories in a background worker, store provenance, and retrieve ranked context](docs/assets/architecture-overview.svg)

**Open-source, reusable long-term memory infrastructure for AI agents and applications.** Capture interaction episodes, extract episodic, semantic, and procedural memories, preserve their sources, and retrieve relevant context through a versioned FastAPI service.

[Architecture](docs/architecture.md) · [Local API docs](http://127.0.0.1:8000/docs) · [Northstar Agent Platform](https://github.com/LuvkushSharma/agent-platform) · [Issues](https://github.com/LuvkushSharma/agentic-memory/issues)

</div>

---

## Why use Agentic Memory?

Give an agent or application durable context across sessions without coupling it to one model provider or agent framework. The API records source episodes, processes extraction asynchronously, and returns scoped memories with provenance so applications can see why a result was retrieved.

**Core capabilities:** tenant-scoped episode capture, background LLM extraction, episodic/semantic/procedural memory types, lexical/semantic/hybrid search, source-linked results, API-key authentication, local SQLite development, MongoDB Atlas records, Pinecone semantic search, metrics, and a Grafana dashboard.

## Related Northstar services

- [Agent Platform API](https://github.com/LuvkushSharma/agent-platform) — authenticated application and tenant boundary.
- [Workflow Management Service](https://github.com/LuvkushSharma/workflow-management-service) — durable Temporal workflow orchestration.
- [Northstar Studio Console](https://github.com/LuvkushSharma/agent-platform-console) — visual agent and workflow workspace.


## Contents

- [Why use Agentic Memory?](#why-use-agentic-memory)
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

The service has a FastAPI API, a background extraction worker, tenant-scoped storage, and lexical, semantic, and hybrid retrieval. It uses SQLite for local development, MongoDB Atlas for hosted durable records, and Pinecone for hosted semantic vector search. Metrics and a local Grafana dashboard are included.

## Architecture

```mermaid
flowchart TB
    App[Agent or application] -->|1. Send an event| API[FastAPI API]
    API -->|2. Save event and work ticket| DB[(MongoDB Atlas<br/>or local SQLite)]
    DB -->|3. Worker claims pending ticket| Worker[Background worker]
    Worker -->|4. Event text| LLM[Extraction model\nGemini or OpenRouter]
    LLM -->|5. Typed memory candidates| Worker
    Worker -->|6. Candidate text| Embed[Embedding model\nGemini Embedding]
    Embed -->|7. local vectors or Pinecone integrated text| Worker
    Worker -->|8. Save memories and source links| DB
    Worker -->|Upsert vectors| Pinecone[(Pinecone index)]
    App -->|9. Ask for relevant memories| API
    API -->|Query Pinecone + SQL lexical search| Pinecone
    API -->|10. Search and return ranked results| App

    classDef person fill:#e8f1ff,stroke:#3266a8,color:#12243a
    classDef service fill:#e9f7ef,stroke:#34855a,color:#183b27
    classDef model fill:#fff2d9,stroke:#b17b17,color:#4a3510
    classDef storage fill:#f1eaff,stroke:#7857a6,color:#2b1d40
    class App person
    class API,Worker service
    class LLM,Embed model
    class DB,Pinecone storage
```

**How to read this:** the API quickly saves the original event and a “please process this” ticket. The worker does the slower model work in the background. The memory record and source link stay in MongoDB Atlas in hosted mode or SQLite during local development. Pinecone stores hosted semantic vectors in a namespace derived from the authenticated tenant; local development stores vectors as JSON in SQLite. When an agent searches later, results are hydrated from the configured record store and returned through the API.

The complete design, data lifecycle, API contract, and implementation decisions are in the [High-Level Design](docs/architecture.md).

### Saving and finding a memory

```mermaid
flowchart LR
    subgraph Save[Save an event]
        E[Conversation or event] --> API1[Memory API]
        API1 --> Q[(Episode plus pending operation)]
        Q --> W[Worker]
        W --> LLM[Extraction LLM]
        LLM --> M[Useful memory text]
        M --> EM[Embedding model]
        EM --> V[Vector: a list of 768 numbers]
        M --> STORE[(MongoDB Atlas / SQLite<br/>Memory row and provenance)]
        V --> PC[(Pinecone vector index)]
    end
    subgraph Find[Find a memory later]
        ASK[New question] --> API2[Search API]
        API2 -->|question text| EM2[Embedding model]
        EM2 -->|question vector| COS[Cosine similarity]
        PC -->|saved vectors| COS
        API2 -->|exact words| KEY[Keyword search]
        COS --> MERGE[Combine rankings]
        KEY --> MERGE
        MERGE --> HIT[Ranked memories with source]
    end
    classDef input fill:#e8f1ff,stroke:#3266a8,color:#12243a
    classDef process fill:#e9f7ef,stroke:#34855a,color:#183b27
    classDef model fill:#fff2d9,stroke:#b17b17,color:#4a3510
    classDef data fill:#f1eaff,stroke:#7857a6,color:#2b1d40
    class E,ASK,HIT input
    class API1,API2,W,COS,KEY,MERGE process
    class LLM,EM,EM2 model
    class Q,M,V,STORE,PC data
```

## Memory model

| Type | Purpose | Example |
| --- | --- | --- |
| **Episodic** | A compact memory of a particular event or outcome, with a time and source | “The CSV import failed because the date column was malformed.” |
| **Semantic** | Reusable facts and preferences about a person, agent, or world | “The user prefers Python.” |
| **Procedural** | A reusable method or learned way to do something | “Validate the date format before importing the CSV.” |

These are the service's three long-term memory types. “Fact-based” and “preference” describe examples of **semantic** memories; they are not separate types in our code. An **episode** is the original source event, while an **episodic memory** is a shorter useful takeaway extracted from it. The agent that calls this service keeps its current conversation and task context; this service does not implement that short-term working memory. The three types share the same database and API.

## Is this a vector database?

Hosted semantic vectors live in Pinecone; episode, memory, account-key, and operation records remain in MongoDB Atlas. MongoDB is authoritative for content and provenance while Pinecone handles nearest-neighbor retrieval.

- **Locally:** SQLite stores vectors as JSON and Python computes cosine similarity for small development datasets.
- **Hosted Pinecone:** configure `MEMORY_VECTOR_STORE=pinecone`, `PINECONE_API_KEY`, and `PINECONE_INDEX_HOST`. The Northstar Pinecone document index can store both knowledge and memory documents: Northstar knowledge keeps its namespace, while this service writes memory documents to a separate hashed tenant namespace. Memory uses the index's integrated `chunk_text` embedding, so it does not need a Gemini embedding key or another memory index. The API rechecks scope and lifecycle filters against MongoDB before returning results.

In local mode, Gemini converts memories and search text into 768-number vectors, and the service compares them with cosine similarity. In hosted Pinecone mode, Pinecone embeds the saved memory text and search query with the model configured on the `chunk_text` field. Hybrid search combines semantic matches with keyword matches.

## Quick start

### Requirements

- Python 3.12 or newer
- `pip`

The project uses SQLite for local development and MongoDB Atlas plus Pinecone in hosted mode. PostgreSQL remains an optional SQLAlchemy adapter for environments that choose it; switching storage is controlled by the persistence adapter setting.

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

After switching a deployment from pgvector to Pinecone, the migration keeps memory records but drops old vector rows. Generate vectors in the selected store after upgrading:

```bash
python -m agentic_memory.admin backfill-embeddings
```

This creates missing local embeddings or upserts existing memory text into Pinecone's integrated `chunk_text` field. New API and worker-created memories use the same configured path automatically. The command processes bounded batches; run it after changing embedding models to rebuild the full set before relying on semantic results.

Start the service:

```bash
python -m uvicorn agentic_memory.main:app --reload
```

In a second terminal, with the same virtual environment active, start the extraction worker:

```bash
python -m agentic_memory.worker
```

The API stores episodes and returns an operation ID immediately. The worker reads pending operations, asks the configured LLM to extract memories, then stores each memory with either a local embedding or a Pinecone document for integrated embedding. Keep both processes running while trying episode ingestion.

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

Local mode uses Gemini `gemini-embedding-001` independently of the extraction LLM. Hosted Pinecone mode uses the index's integrated `chunk_text` embedding for create and semantic search; `GEMINI_API_KEY` is needed only if Google Gemini is also selected for extraction. Search `score` is mode-specific: term overlap for lexical, Pinecone semantic similarity for semantic, and reciprocal-rank fusion for hybrid.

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
| `GET` | `/v1/episodes/{episode_id}` | Read a source event within the authenticated tenant | Available |
| `DELETE` | `/v1/episodes/{episode_id}` | Delete an episode and its linked derived data within scope | Available |
| `POST` | `/v1/memories` | Create a scoped, typed memory | Available |
| `POST` | `/v1/memories/search` | Hybrid by default; lexical or semantic mode is selectable | Available |
| `GET` | `/v1/memories/{memory_id}` | Get a memory within its scope | Available |
| `DELETE` | `/v1/memories/{memory_id}` | Delete a memory within its scope | Available |
| `GET` | `/v1/operations/{id}` | Check asynchronous extraction status | Available |
| `GET` | `/v1/operations` | List extraction operations with tenant-scoped cursor pagination | Available |
| `DELETE` | `/v1/operations/{id}` | Cancel an operation that is still pending | Available |

## Metrics dashboard

The API exposes Prometheus-formatted service metrics at `GET /metrics`; the worker exposes its own internal scrape endpoint on port `8003`. Both require a separate random bearer token of at least 32 characters (`MEMORY_METRICS_TOKEN` and `MEMORY_WORKER_METRICS_TOKEN`). The worker endpoint binds to loopback by default. Prometheus collects those measurements; Grafana displays them as charts and evaluates alert rules. They solve different jobs: `/metrics` is a machine-readable monitoring endpoint, while Grafana is the human-facing dashboard. The bundled local dashboard shows API request volume, HTTP status rates, p50/p95 latency and readiness, plus pending/running extraction queue depth, failed operation count, worker outcomes, extraction duration, and the number of firing alerts. Metric labels use route templates and never include tenant or user identifiers.

To start the local stack, add long random values for `GRAFANA_ADMIN_PASSWORD`, `MEMORY_METRICS_TOKEN`, and `MEMORY_WORKER_METRICS_TOKEN` to `.env`. Create `.local/metrics-api-token` and `.local/metrics-worker-token` with the matching token values; these files are mounted read-only by Prometheus and should remain private. Then run `docker compose up --build`. Open [Grafana](http://127.0.0.1:3000) and sign in with the configured admin user/password. Prometheus is available at [127.0.0.1:9090](http://127.0.0.1:9090). Both ports are bound to localhost. The dashboard and alert rules are provisioned from `monitoring/`; they are a local starting point, not a configured notification destination. See [metrics and alert design](docs/architecture.md#metrics-and-alerts).

## Render deployment with MongoDB Atlas and Pinecone

Create two Render services from this repository and Dockerfile: a Web Service for the API and a Background Worker for extraction. Set the same environment variables on both services. The API listens on Render's `$PORT`; its health check path is `/ready`. The worker start command is `python -m agentic_memory.worker`.

Set these hosted values on both services: `APP_ENV=production`, `PERSISTENCE_PROVIDER=mongodb`, `MONGO_DB_URI_TEMPLATE=mongodb+srv://<username>:<password>@<cluster-host>/`, `MONGO_DB_USER_NAME`, `MONGO_DB_USER_PASSWORD`, `MONGO_DB_NAME=agentic_memory`, `MEMORY_VECTOR_STORE=pinecone`, `PINECONE_API_KEY`, and `PINECONE_INDEX_HOST`. Pinecone's integrated `chunk_text` embedding handles memory embedding and search. Also set the extraction provider/model and matching API key: `MEMORY_LLM_PROVIDER=google`, `MEMORY_LLM_MODEL=gemini-3.5-flash-lite`, and `GEMINI_API_KEY` (or choose OpenRouter and set `OPENROUTER_API_KEY`). Generate independent random values for `MEMORY_METRICS_TOKEN` and `MEMORY_WORKER_METRICS_TOKEN`; set a shared random `MEMORY_GATEWAY_KEY` on this service and Northstar if platform gateway calls will use it.

Use the existing Pinecone document index with its integrated `chunk_text` embedding. Do not create a separate 768-dimensional Gemini vector index for memory. Use the index host URL shown by Pinecone, not its console URL. On first startup MongoDB creates the database collections and indexes. Atlas Network Access must allow the deployment's outbound connections; Atlas M0 has a 512 MB storage cap and is suitable for a prototype, not a capacity guarantee.

After the API is up, open the Render Shell for either service and create a tenant API key if you need direct service access: `python -m agentic_memory.admin create-api-key --tenant-id northstar --name northstar-platform`. Copy the printed bearer key once. If Northstar uses the shared gateway credential, configure the same `MEMORY_GATEWAY_KEY` on both APIs instead. Never put either value in the frontend.

Render's free Web Services spin down when idle and have no persistent disk; MongoDB Atlas and Pinecone provide the durable data stores. Render does not offer free Background Workers, so episode extraction needs a paid worker instance for continuous processing. See [Render free limits](https://render.com/docs/free), [Render Web Services](https://render.com/docs/web-services), and [Render Background Workers](https://render.com/docs/background-workers).

## Configuration

Set `DATABASE_URL` to override the local SQLite database. Hosted persistence uses the Mongo settings in `.env.example`; copy that file to `.env` for local-only settings, and keep it ignored by Git. `MEMORY_LLM_PROVIDER` and `MEMORY_LLM_MODEL` control extraction. Local mode uses `MEMORY_EMBEDDING_PROVIDER`, `MEMORY_EMBEDDING_MODEL`, and `MEMORY_EMBEDDING_DIMENSIONS` for embeddings. Pinecone mode uses the index's integrated `chunk_text` model, so these embedding settings and a Gemini key are unnecessary unless Gemini is also the extraction provider. Optional Langfuse tracing starts when both Langfuse keys are configured. Raw episode text, memory contents, and search queries are not exported to Langfuse. See [the HLD](docs/architecture.md) for deployment requirements.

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

To check the whole internal flow without internet or model calls, run the end-to-end test:

```bash
PYTHONPATH=. python -m pytest -q tests/integration/test_episode_worker_semantic_search.py
```

It sends a synthetic episode through the API, runs the worker logic with a fake extractor and embedding model, confirms the memory and its vector were stored with the source link, then searches it with semantic mode. It is repeatable without changing your local database or calling an external provider. The separate opt-in model evaluations below test actual extraction/retrieval model behavior.

The 12-case retrieval eval set checks semantic ranking against paraphrases and hard negatives. It measures hit rate at 3, mean reciprocal rank, and precision at 3:

```bash
python -m evals.run_memory_retrieval --confirm-model-calls
```

This sends only synthetic queries and memories to the configured Google embedding model. Reports are written under ignored `.local/evaluations/`.

## Local PostgreSQL and Pinecone reference

The optional Compose setup runs PostgreSQL, a one-shot migration, the API, and one worker in separate containers. Set `MEMORY_VECTOR_STORE=pinecone` and the Pinecone credentials to exercise hosted vector search; local mode can be used without Pinecone. On Render, use MongoDB Atlas for durable episodes, memories, API keys, and operation queue records, plus Pinecone for vectors. The API and worker must share the MongoDB and Pinecone settings.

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
