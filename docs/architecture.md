# Agentic Memory — High-Level Design

**Status:** v1 architecture decisions recorded; service foundation, scoped memory API, episode ingestion, extraction worker, and initial model-quality eval set implemented.
**Last reviewed:** 2026-11-29

## 1. Purpose

Agentic Memory is a standalone service that applications use to preserve useful information across interactions. It accepts event records, derives durable memories, and returns relevant memories to an authorized caller. A future agent runtime will consume the service through its public API.

The design keeps source events and reusable memories distinct. This allows the system to retain provenance, represent changing facts over time, and make retrieval explainable.

## 2. Design goals

- Provide a stable HTTP API that works with different agent frameworks and model providers.
- Separate event capture from durable memory extraction and retrieval.
- Support episodic, semantic, and procedural memory with explicit scope and provenance.
- Isolate data by tenant and caller-defined user, agent, and session identifiers.
- Make saves durable and searchable while keeping slow extraction work off the conversation request path.
- Start with a simple deployable architecture and add infrastructure only when requirements justify it.

### Out of scope for v1

- Running an agent loop or managing tools/MCP servers. Those belong to the later agent platform.
- A Neo4j knowledge base or general document GraphRAG. The memory service focuses on interaction-derived state.
- Supporting every possible memory taxonomy or a separate database per category.
- Training or fine-tuning a model.

## 3. Decisions

| Area | v1 decision | Reason |
| --- | --- | --- |
| Runtime and API | Python 3.12+ with FastAPI; REST/JSON under `/v1` | Typed request/response models and generated OpenAPI docs provide a clear integration contract. |
| Local development | SQLite through SQLAlchemy | The service can run locally without a database server. This is a development adapter, not the production deployment target. |
| Deployed storage | PostgreSQL with `pgvector` | Keeps structured records, metadata, provenance, and embeddings together. `pgvector` supports exact and approximate vector search inside PostgreSQL. |
| ORM and migrations | SQLAlchemy 2.x and Alembic | Relational mapping and explicit schema migrations keep database changes reviewable. |
| Durable types | `episodic`, `semantic`, `procedural` | Covers events, reusable facts/preferences, and reusable methods. Working context stays in the agent runtime. |
| Source records | Store episodes separately from derived memories and link them by ID | Preserves event context and provenance without treating every transcript turn as a durable fact. |
| Retrieval | Scope filters first, then hybrid lexical/vector ranking and recency | Exact terms, meaning, time, and caller scope solve different retrieval problems. The first implementation may ship lexical retrieval before embeddings are configured. |
| Extraction | Provider-neutral `MemoryExtractor` interface | Model choice can change without changing the API or stored memory contract. |
| Embeddings | Provider-neutral `EmbeddingProvider` interface; record model and dimensions with each embedding | Prevents silently mixing vectors created by incompatible models. |
| Async work | PostgreSQL-backed job/outbox table and a separate worker; no Kafka in v1 | Extraction can be slow, while a durable database job avoids an extra broker and can be scaled independently from the API. |
| Authentication | API keys map callers to a tenant; tenant identity comes from credentials, not request JSON | Prevents callers from selecting another tenant's data by changing a payload field. Local development may use a single configured tenant. |
| Extraction model configuration | A provider adapter will resolve a tenant-owned model profile; local development may use one provider key from environment variables | Applications can change provider/model without coupling memory records or agent identity to one vendor. Credentials must not be selected by an untrusted actor ID or stored as plaintext in memory records. |

The current local API deliberately uses one fixed `local` tenant and has no API-key authentication yet. It is suitable for local development only. Tenant credential resolution and enforcement are required before a shared or public deployment.

For local development, the extraction worker reads one provider/model pair and its key from `.env`. This is not a per-customer credential store. In a multi-tenant version, authentication will establish the tenant; a tenant-owned provider profile will select the provider and model, and a secret manager or encrypted credential store will resolve its key. An agent/actor identifier can select a profile only within that authenticated tenant. This supports switching models without treating an actor ID as proof of identity.

Official references: [FastAPI type hints and validation](https://fastapi.tiangolo.com/python-types/), [FastAPI request models and OpenAPI docs](https://fastapi.tiangolo.com/tutorial/body/), [pgvector](https://github.com/pgvector/pgvector), [SQLAlchemy PostgreSQL support](https://docs.sqlalchemy.org/en/20/dialects/postgresql.html), [Gemini API key setup](https://ai.google.dev/gemini-api/docs/get-started), [Gemini structured output](https://ai.google.dev/gemini-api/docs/structured-output), [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing), [OpenRouter authentication](https://openrouter.ai/docs/api/api-reference/chat/send-chat-completion-request), [OpenRouter free models and limits](https://openrouter.ai/collections/free-models), and [OWASP secrets management guidance](https://cheatsheetseries.owasp.org/cheatsheets/Secrets_Management_Cheat_Sheet.html).

## 4. Memory taxonomy and record model

Memory type describes **why the information is retained**. Scope describes **who can retrieve it**. Storage describes **how it is represented**. Keep those dimensions independent.

| Type | Definition | Example |
| --- | --- | --- |
| `episodic` | A specific event with context and time | A deployment failed after a schema migration. |
| `semantic` | A reusable fact, relationship, or preference | A user prefers concise technical explanations. |
| `procedural` | A reusable method or behavior learned from an outcome | Run the migration check before deploying. |

Preferences are semantic memories, not a separate required store. Working memory (the current task, messages, and intermediate tool results) remains in the agent runtime. A source episode may lead to several memories, and a memory can retain a link to the episode that supports it.

### Core entities

**Episode** — an immutable record of an interaction, observation, or task event. Contains a stable ID, tenant and caller scope, event time, source, content or approved excerpt, metadata, and optional expiry time. Raw-content retention is configurable; deployments must define a retention policy.

**Memory** — a reusable item. Contains a stable ID, tenant and caller scope, type, content, source episode ID (when known), optional superseding memory ID, confidence/provenance, valid-time interval when applicable, metadata, lifecycle status, and creation/update timestamps.

**Operation** — status for asynchronous extraction work: accepted, running, succeeded, or failed, with timestamps and a safe error summary.

Updates should preserve history. A new fact that changes a prior fact supersedes it with a validity boundary; explicit deletion removes the selected memory and follows the configured source-retention policy. We do not store hidden chain-of-thought as memory.

## 5. Component architecture

```mermaid
flowchart TB
    Client[Agent application]
    API[FastAPI REST API]
    Auth[Tenant authentication]
    DB[(PostgreSQL + pgvector)]
    Jobs[Outbox / operation queue]
    Worker[Extraction worker]
    Extractor[MemoryExtractor adapter]
    Embedder[EmbeddingProvider adapter]
    Retriever[Scoped hybrid retriever]

    Client -->|episodes, writes, search| API
    API --> Auth
    API -->|save episode + job in one transaction| DB
    API -->|direct memory write| DB
    Jobs --> DB
    Worker -->|claim and update operation| DB
    Worker --> Extractor
    Worker --> Embedder
    Worker -->|source-linked memories + embeddings| DB
    API --> Retriever
    Retriever --> DB
    Retriever -->|ranked memories + provenance| API
    API --> Client
```

The local SQLite adapter is used for the initial persistence milestone. PostgreSQL is the deployment target; vector search and the durable worker queue are enabled there. API schemas and domain rules remain database-independent.

## 6. Request and data flows

### Episode ingestion

1. The caller submits an episode and user/agent/session scope.
2. Authentication establishes `tenant_id`; the caller cannot override it in the body.
3. The API stores the episode and a pending extraction operation in one database transaction.
4. The API returns `202 Accepted` with the operation ID so the chat request does not wait for model extraction.
5. A separately run worker claims the operation, sends the episode content to the configured provider/model, extracts typed memory candidates, links them to the source episode, then marks the operation complete or failed.
6. The caller can poll the operation endpoint. A later search returns the created memories.

The local worker uses one provider/model configuration for the whole development instance. Episode content leaves the local service when extraction runs, so review the provider's current data-use and retention terms before sending sensitive conversations. Use synthetic examples while developing.

### Direct memory write

An application may create a reviewed/explicit memory directly. The API validates its type and scope, writes it synchronously, and returns the memory record. This supports corrections, imports, and systems that perform extraction themselves.

### Retrieval

1. The caller submits a query, at least one user/agent/session scope value, optional memory types, and a bounded result limit.
2. The service applies tenant and scope filters before ranking.
3. The planned retriever combines lexical and vector relevance with recency; the current implementation uses lexical term matching and recency, and returns selected records with their provenance.
4. The calling agent decides how to place the returned memories into its prompt.

The service does not automatically inject results into an LLM prompt. Keeping this decision with the caller makes the API usable by different runtimes.

## 7. Initial API contract

All endpoints are JSON over HTTPS outside local development. The API key identifies a tenant; IDs in the body further scope memories within that tenant.

| Method | Path | Behavior |
| --- | --- | --- |
| `GET` | `/health` | Liveness check. |
| `GET` | `/ready` | Readiness check including storage connectivity. |
| `POST` | `/v1/episodes` | Persist an episode and enqueue extraction; return `202` plus operation ID. |
| `POST` | `/v1/memories` | Create an explicit typed memory synchronously. |
| `POST` | `/v1/memories/search` | Search using a query, required scope, optional types/time filters, and result limit. |
| `GET` | `/v1/memories/{memory_id}` | Fetch one memory inside the authenticated tenant and supplied scope. |
| `DELETE` | `/v1/memories/{memory_id}` | Delete one memory inside the authenticated tenant and supplied scope. |
| `GET` | `/v1/operations/{operation_id}` | Read extraction status and safe error information. |

The current endpoints validate request/response schemas through generated OpenAPI. Authentication headers, pagination, idempotency, and automatic recovery of operations left running by a worker crash remain future work.

## 8. Security, privacy, and reliability

- Derive tenant scope from API credentials. Enforce tenant and user/agent/session predicates on every read and write.
- Store only the episode content required by extraction and provenance; make retention configurable and document deletion behavior.
- Keep model/provider keys in environment configuration or a secret manager, never in source control.
- Do not log raw conversation text or credentials. Log IDs, operation state, latency, and provider error categories.
- Use OpenTelemetry-compatible instrumentation and Langfuse as the planned first trace/evaluation UI. Keep instrumentation behind a small adapter so the memory service and future agent runtime stay framework/provider agnostic; redact episode text and credentials before exporting traces.
- Use database transactions so an episode and its extraction job cannot become inconsistent.
- Keep provider calls outside database transactions; commit extracted memories and operation success together.
- The initial worker does not retry or recover jobs left running by a crash; add leases, idempotency, and retry limits before running multiple workers in a deployment.
- Apply bounded request sizes, result limits, and extraction timeouts.
- Require API-key authentication before exposing the service beyond localhost.

## 9. Implementation milestones

1. **Service foundation:** configuration, SQLAlchemy session management, portable schema, and migrations. Complete.
2. **Memory API:** typed create/get/delete, scoped filters, and lexical search. Complete.
3. **Episode ingestion:** source event persistence, durable operation records, and a separate worker. Initial slice complete; lease recovery and retries remain.
4. **Extraction:** pluggable Gemini/OpenRouter model adapters, schema validation, candidate deduplication, provenance, and a synthetic regression eval set are implemented. Confidence policy, cross-episode deduplication, and supersession remain.
5. **Semantic retrieval:** pluggable embeddings, pgvector storage, hybrid ranking, and retrieval evaluation.
6. **Deployment readiness:** tenant API keys, retention controls, structured observability, and container deployment.

The **Service foundation** milestone is complete: SQLAlchemy configuration, episode/memory/operation records, Alembic migrations, and a database readiness check. The **Memory API** supports scoped direct creation, retrieval, deletion, and lexical search. Episode ingestion commits a source event and pending operation together; a separately run worker calls the configured Gemini or OpenRouter adapter and stores validated, source-linked memories. The local implementation currently uses SQLite and a single worker. PostgreSQL/pgvector, worker lease recovery, and deployment-scale concurrency remain future work.

## 10. Research notes

Provider designs informed the separation of episodes, facts, access patterns, and provenance:

- **Mem0** describes extracting and retrieving salient information from conversations, with graph memory for relationships. [Paper](https://arxiv.org/abs/2504.19413) · [Add-memory API](https://github.com/mem0ai/mem0/blob/main/docs/core-concepts/memory-operations/add.mdx)
- **Zep / Graphiti** stores raw episodes and derives time-aware entities and relationships. [Paper](https://arxiv.org/abs/2501.13956) · [Graphiti docs](https://help.getzep.com/graphiti/getting-started/welcome)
- **Letta** distinguishes prompt-resident memory blocks from on-demand archival memory. [Memory blocks](https://docs.letta.com/v1-sdk/memory/memory-blocks) · [Archival memory](https://docs.letta.com/v1-sdk/memory/archival-memory)
- **LangMem** documents semantic, episodic, and procedural memory, including structured profiles and searchable collections. [Concepts](https://langchain-ai.github.io/langmem/concepts/conceptual_guide/)

These systems use different abstractions; this design borrows patterns, not a vendor's taxonomy as a fixed standard.

## 11. Memory extraction evaluations

`evals/datasets/memory_extraction_v1.jsonl` is a small synthetic golden set covering stable facts and preferences, procedures, notable episodes, irrelevant conversation, unsupported inferences, duplicates, and prompt-injection/secret-leak cases. `python -m evals.run_memory_extraction` calls the selected provider once per case and writes a JSON report under ignored `.local/evaluations/`; the CLI requires an explicit `--confirm-model-calls` flag. On a provider error it stops early, reports unattempted cases separately, and leaves quality metrics unavailable for cases without model output.

The initial scorer checks expected facts by type and phrase, allowing one memory to express multiple expected facts or several memories to express them separately. It reports precision, recall, false positives/negatives, invalid model outputs, provider errors, and forbidden-string hits. Deterministic grading is inexpensive and repeatable when the expected facts are known. Phrase matching can still miss valid paraphrases, so the score is a regression signal and each model change should be reviewed with sample outputs. Add cases when product behavior is clarified; keep the dataset synthetic. A future stage can compare models and add a rubric-based judge for qualities that phrase matching cannot score. This follows the general evaluation workflow of using task-specific examples and computation-based metrics when ground truth is available; [Google's evaluation overview](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/evaluation-overview) describes these metric categories and dataset-first comparisons.
