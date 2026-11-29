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
- [Roadmap](#roadmap)

## Overview

Agentic Memory is a standalone service that applications can call to preserve useful information across interactions. It keeps event history separate from reusable memories and links derived memories to their source, so callers can retrieve relevant context and understand where it came from.

The service is designed to be consumed by independent applications, including a future agent runtime. Its API and storage layers are separate from any specific agent framework or model provider.

### Current status

The FastAPI service, database configuration, typed persistence schema, migrations, and health/readiness checks are in place. The scoped memory API, extraction worker, and semantic retrieval are the next implementation milestones.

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
    Extractor[Pluggable extraction model] -. planned .-> Core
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
```

Apply the database schema, then start the service:

```bash
alembic upgrade head
python -m uvicorn agentic_memory.main:app --reload
```

Open [the health endpoint](http://127.0.0.1:8000/health) to confirm the service is running, [the readiness endpoint](http://127.0.0.1:8000/ready) to check storage connectivity, or explore the generated [interactive API page](http://127.0.0.1:8000/docs).

<details>
<summary>Use another supported Python version</summary>

Replace `python3.15` with the versioned interpreter you have installed, for example `python3.12` or `python3.14`.

</details>

## API

FastAPI publishes an OpenAPI schema and interactive Swagger UI at `/docs` while the service is running. The initial surface is intentionally small; memory endpoints will be added against the contract in the HLD.

| Method | Path | Purpose | Status |
| --- | --- | --- | --- |
| `GET` | `/health` | Liveness check | Available |
| `GET` | `/ready` | Storage connectivity check | Available |
| `POST` | `/v1/episodes` | Record an event or conversation episode | Planned |
| `POST` | `/v1/memories` | Create a typed memory | Planned |
| `POST` | `/v1/memories/search` | Retrieve relevant memories within a scope | Planned |
| `GET` | `/v1/operations/{id}` | Check asynchronous extraction status | Planned |

## Configuration

Set `DATABASE_URL` to override the local SQLite database. For PostgreSQL, use a URL such as `postgresql+psycopg://user:password@localhost:5432/agentic_memory`. Keep credentials in the local environment, never in Git.

## Roadmap

- [x] Repository scaffold and FastAPI health endpoint
- [x] Memory and episode data model with persistence
- [ ] Scoped memory API and lifecycle operations
- [ ] Extraction worker and pluggable model provider
- [ ] Hybrid retrieval with embeddings and metadata filters
- [ ] Authentication, observability, and deployment guidance

## License

No license has been selected yet.
