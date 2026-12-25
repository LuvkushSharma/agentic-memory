# Agentic Memory — High-Level Design

**Status:** v1 API, tenant-key authentication, worker leases/retries, semantic/hybrid retrieval, optional Langfuse tracing, tenant extraction profiles, request lifecycle controls, Prometheus metrics, and a local Grafana dashboard are implemented. Production deployment hardening items remain listed below.
**Last reviewed:** 2026-12-06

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
| Deployed storage | MongoDB Atlas plus Pinecone | Keeps structured records, metadata, provenance, and the durable worker queue in MongoDB. Pinecone provides hosted semantic vector search separately. |
| ORM and migrations | SQLAlchemy 2.x and Alembic | Relational mapping and explicit schema migrations keep database changes reviewable. |
| Durable types | `episodic`, `semantic`, `procedural` | Covers events, reusable facts/preferences, and reusable methods. Working context stays in the agent runtime. |
| Source records | Store episodes separately from derived memories and link them by ID | Preserves event context and provenance without treating every transcript turn as a durable fact. |
| Retrieval | Apply tenant, scope, lifecycle, and validity-time filters; rank by lexical terms and/or vector cosine similarity; combine hybrid results with reciprocal-rank fusion | Exact wording and related meaning are different signals. Applying access and validity filters before returning results protects scope and hides expired/superseded memories. |
| Extraction | Provider-neutral `MemoryExtractor` interface | Model choice can change without changing the API or stored memory contract. |
| Embeddings | Local development uses Google Gemini `gemini-embedding-001` at 768 dimensions. Hosted Pinecone uses integrated embedding on the document index's `chunk_text` field. | Pinecone handles memory text and query embedding with the same configured hosted model. MongoDB records the embedding identity and dimension; no vector is stored there in hosted mode. |
| Async work | PostgreSQL-backed job/outbox table and a separate worker; no Kafka in v1 | Extraction can be slow, while a durable database job avoids an extra broker and can be scaled independently from the API. |
| Authentication | High-entropy bearer API keys map callers to a tenant; only a hash and lookup prefix are stored | Prevents callers from selecting another tenant by changing request data. Keys are provisioned/revoked through an operator CLI and tenant identity comes from the credential. |
| Extraction model configuration | Operator-managed tenant profiles select a provider/model and reference an operator-provisioned worker environment secret; no profile falls back to local process configuration | Applications can use different extraction models by authenticated tenant. Credential material stays outside the database; use a managed secret manager before public multi-customer operation. |

The API now authenticates all data routes with tenant-scoped bearer keys. Health and readiness remain public for infrastructure probes. Keys are provisioned and revoked through the operator CLI; the full secret is shown only at creation and is never stored in the database. Tenant provider/model profiles are also provisioned by the operator CLI. A profile is keyed by the authenticated tenant and contains a provider, model, and credential environment-variable reference. The worker resolves that reference at extraction time; the credential itself is never stored in the database. A tenant with no profile uses the process-wide development configuration. This is not a public customer credential-management API.

For the current single-deployment implementation, operators provision secrets into the worker environment using `TENANT_GEMINI_*` or `TENANT_OPENROUTER_*` names, then associate the variable name with the profile through `set-llm-profile`. Delete a profile with `delete-llm-profile`. Environment references keep this first implementation simple and avoid plaintext keys in database rows, but they are not a managed secret service. Before multi-customer public use, replace the resolver with a cloud secret manager, restrict who can create profiles, audit rotations, and validate that worker replicas receive secret updates. The authenticated tenant ID—not a caller-chosen actor ID—selects the profile.

Embedding is separate from the extraction LLM. Local mode uses `GEMINI_API_KEY` to embed memory text and queries. Hosted Pinecone mode sends each memory as a document with `chunk_text`; Pinecone embeds it on write and embeds plain-text queries on search. The Northstar Knowledge and Agentic Memory services can share the document index because they use separate namespaces. Memory data is placed in a hashed tenant namespace; MongoDB remains authoritative for memory records and stores the index model identity and dimension for reconciliation. SQLite stores local JSON vectors and performs in-process cosine ranking. The API defaults to hybrid search, combining lexical and semantic rankings with reciprocal-rank fusion (RRF), which does not assume that term counts and cosine similarity share a score scale. A lexical-only mode remains available for exact terms.

In local mode, embedding generation sends memory text and semantic/hybrid queries to Google. Hosted Pinecone mode sends memory text to Pinecone's integrated embedding model. Langfuse metadata contains only embedding model, task, dimensions, and text/vector counts.

Official references: [Pinecone upsert documents](https://docs.pinecone.io/reference/api/2026-10/data-plane/upsert_documents), [Pinecone search documents](https://docs.pinecone.io/reference/api/2026-10/data-plane/search_documents), [Pinecone delete documents](https://docs.pinecone.io/reference/api/2026-10/data-plane/delete_documents), [Pinecone namespaces and multitenancy](https://docs.pinecone.io/guides/data/implement-multitenancy), [Gemini embeddings](https://ai.google.dev/gemini-api/docs/embeddings), [Gemini structured output](https://ai.google.dev/gemini-api/docs/structured-output), [OpenRouter authentication](https://openrouter.ai/docs/api/api-reference/chat/send-chat-completion-request), and [OWASP secrets management guidance](https://cheatsheetseries.owasp.org/cheatsheets/Secrets_Management_Cheat_Sheet.html).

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

**Operation** — status for asynchronous extraction work: pending, running, succeeded, failed, or cancelled, with attempt counts, retry timing, lease expiry, timestamps, and a safe error summary.

Updates should preserve history. A new fact that changes a prior fact supersedes it with a validity boundary; explicit deletion removes the selected memory and follows the configured source-retention policy. We do not store hidden chain-of-thought as memory.

## 5. Component architecture

```mermaid
flowchart TB
    Client[Agent application]
    API[FastAPI REST API]
    Auth[Tenant authentication]
    DB[(PostgreSQL)]
    Pinecone[(Pinecone vector index)]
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
    Worker -->|source-linked memories| DB
    Worker -->|tenant namespace vector upsert| Pinecone
    API -->|local query embedding| Embedder
    API --> Retriever
    Retriever -->|semantic nearest neighbors| Pinecone
    Retriever -->|hydrate and recheck scope| DB
    Retriever -->|ranked memories + provenance| API
    API --> Client
```

SQLite is the local development adapter. Hosted deployments use MongoDB Atlas for durable structured records and the worker queue, and Pinecone for semantic vectors. API schemas and domain rules remain database-independent.

## 6. Request and data flows

### Episode ingestion

1. The caller submits an episode and user/agent/session scope.
2. Authentication establishes `tenant_id`; the caller cannot override it in the body.
3. The API stores the episode and a pending extraction operation in one database transaction.
4. The API returns `202 Accepted` with the operation ID so the chat request does not wait for model extraction.
5. A separately run worker claims the operation, sends the episode content to the configured provider/model, extracts typed memory candidates, links them to the source episode, then marks the operation complete or failed.
6. The caller can poll the operation endpoint. A later search returns the created memories.

Each worker operation selects the model profile for the episode's authenticated tenant; if that tenant has no profile, the worker uses the service-wide environment configuration. Episode content leaves the local service when extraction runs, so review the provider's current data-use and retention terms before sending sensitive conversations. Use synthetic examples while developing.

### Direct memory write

An application may create a reviewed/explicit memory directly. The API validates its type and scope, writes it synchronously, and returns the memory record. This supports corrections, imports, and systems that perform extraction themselves.

### Retrieval

1. The caller submits a query, at least one user/agent/session scope value, optional memory types, and a bounded result limit.
2. The service authenticates the tenant and applies tenant/scope, lifecycle, validity-time, and memory-type filters.
3. `mode=lexical` ranks by matching terms; `mode=semantic` embeds the query and asks Pinecone for cosine nearest neighbors; `mode=hybrid` combines those results with SQL lexical rankings using RRF. Search results include the chosen mode and ranking score.
4. Pinecone uses a tenant-specific namespace for semantic queries; matching IDs are hydrated from SQL and all tenant, scope, status, and validity filters are rechecked before returning results. SQLite computes cosine similarity in process for small local datasets.
5. The calling agent decides how to place the returned memories into its prompt.

The service does not automatically inject results into an LLM prompt. Keeping this decision with the caller makes the API usable by different runtimes.

## 7. Initial API contract

All data endpoints require `Authorization: Bearer <api-key>` over HTTPS outside local development. The credential identifies a tenant; IDs in the body further scope memories within that tenant. `/health` and `/ready` are public.

| Method | Path | Behavior |
| --- | --- | --- |
| `GET` | `/health` | Liveness check. |
| `GET` | `/ready` | Readiness check including storage connectivity. |
| `POST` | `/v1/episodes` | Persist an episode and enqueue extraction; return `202` plus operation ID. |
| `DELETE` | `/v1/episodes/{episode_id}` | Permanently delete a source event and its linked memories/operation within the supplied scope. |
| `POST` | `/v1/memories` | Create an explicit typed memory synchronously. |
| `POST` | `/v1/memories/search` | Hybrid search by default; accepts `mode=semantic` or `mode=lexical`, required scope, optional memory types, and result limit. |
| `GET` | `/v1/memories/{memory_id}` | Fetch one memory inside the authenticated tenant and supplied scope. |
| `DELETE` | `/v1/memories/{memory_id}` | Delete one memory inside the authenticated tenant and supplied scope. |
| `GET` | `/v1/operations` | List this tenant's operations with cursor pagination (`limit`, `cursor`). |
| `GET` | `/v1/operations/{operation_id}` | Read extraction status and safe error information. |
| `DELETE` | `/v1/operations/{operation_id}` | Cancel an operation that is still pending; a running operation cannot be interrupted. |

The current endpoints validate request/response schemas through generated OpenAPI. Worker leases allow another worker to reclaim an operation after a crash; transient provider failures use bounded retries and backoff. Episode submission supports idempotency keys; the API has a process-local rate limiter and expired-episode cleanup command. Operation listing uses a tenant-filtered cursor so large result sets do not need to be loaded at once. Cancellation is atomic with worker claiming but only applies before a worker starts; it does not terminate a provider request already in flight. Shared/distributed rate limits and tenant lifecycle administration remain future work.

## 8. Security, privacy, and reliability

- Derive tenant scope from API credentials. Enforce tenant and user/agent/session predicates on every read and write.
- Store only the episode content required by extraction and provenance; make retention configurable and document deletion behavior.
- Keep model/provider keys in environment configuration or a secret manager, never in source control.
- Memory content and semantic/hybrid search queries are sent to Google in local embedding mode or to Pinecone's integrated embedding in hosted mode; document consent, provider terms, and retention before processing private data.
- PostgreSQL's approximate neighbor index is shared across tenants, while tenant filters are applied in every query. This enforces result isolation; a shared HNSW index can still affect recall/performance between tenants, so high-scale deployments may need tenant partitioning or separate indexes.
- Do not log raw conversation text or credentials. Log IDs, operation state, latency, and provider error categories.
- Optional Langfuse tracing covers API requests and extraction operations when both keys are configured. Export only route/method/status, opaque IDs, provider/model, and counts/types; raw episode text and memory content are excluded.
- Use database transactions so an episode and its extraction job cannot become inconsistent.
- Keep provider calls outside database transactions; commit extracted memories and operation success together.
- Worker claims use expiring leases and atomic database updates; transient failures retry with capped exponential backoff and stop at a configured attempt limit. This is database-backed queueing, not exactly-once processing; extracted writes must remain safe if a worker crashes during completion.
- Apply bounded request sizes, result limits, and extraction timeouts.
- Enforce API-key authentication and tenant predicates before every data read/write. Configure TLS, shared rate limits, key rotation, and a managed secret store before exposing the service publicly.

### Idempotency, retention, and request limits

`POST /v1/episodes` accepts an optional `Idempotency-Key` header (1–128 characters). The service stores a request fingerprint and enforces uniqueness within the authenticated tenant. Repeating the same key and payload returns the original episode/operation; reusing the key with different content returns `409 Conflict`. Callers should keep a key stable across retries of one logical submission and generate a new key for a new event.

`MEMORY_EPISODE_RETENTION_DAYS` sets a default episode expiry from ingestion time when the caller does not provide `expires_at`; the default `0` disables automatic expiry. Run `python -m agentic_memory.admin purge-expired-episodes` on a schedule to permanently delete expired episodes, their derived memories and linked memories, and their extraction operations. `DELETE /v1/episodes/{episode_id}` performs the same linked-data deletion immediately and requires at least one matching user, agent, or session scope value. Directly created memories without a source episode are unaffected. Configure a backup/restore and deletion policy before enabling short retention windows.

`GET /v1/operations` lists only the authenticated tenant's operations using keyset pagination with `limit` and `next_cursor`. `DELETE /v1/operations/{operation_id}` atomically changes a pending operation to `cancelled`; it returns `409` after a worker has claimed the operation because an in-flight model request cannot be stopped safely.

The API applies a sliding-window limit to `/v1/` routes using `MEMORY_RATE_LIMIT_PER_MINUTE` (default 120 per minute per credential and source IP), returning `429` with `Retry-After`. This limiter is process-local and only suitable as a local/single-process guard; multi-replica deployments need a shared gateway or distributed counter so clients cannot multiply their quota by reaching different replicas. Configure trusted proxy handling before relying on source-IP limits behind a proxy.

## 9. Implementation milestones

1. **Service foundation:** configuration, SQLAlchemy session management, portable schema, and migrations. Complete.
2. **Memory API:** typed create/get/delete, scoped filters, and lexical search. Complete.
3. **Episode ingestion:** source event persistence, durable operation records, and a separate worker. Complete for single-service deployment; lease recovery and bounded retries are implemented.
4. **Extraction:** pluggable Gemini/OpenRouter model adapters, schema validation, candidate deduplication, provenance, and a synthetic regression eval set are implemented. Confidence policy, cross-episode deduplication, and supersession remain.
5. **Semantic retrieval:** Gemini embedding adapter for local mode, Pinecone integrated document embedding for hosted mode, versioned embedding identity, SQLite development fallback, lexical/semantic/hybrid modes, RRF fusion, backfill command, and retrieval evaluation are implemented. Tenant-specific embedding profiles and zero-downtime model migrations remain.
6. **Deployment readiness:** hashed tenant API-key authentication, scoped data access, worker lease/retry recovery, optional privacy-conscious Langfuse traces, tenant provider profiles, episode idempotency and retention cleanup, cursor-paginated operation listing, pending-operation cancellation, process-local API limits, structured metrics/alerts, and Docker Compose deployment reference are implemented. Shared rate limits for multiple replicas, tenant lifecycle administration, managed secrets/TLS, backup/restore, alert delivery, and production deployment validation remain.

The service implements tenant-scoped API keys and operator-managed extraction profiles, direct memory CRUD, asynchronous episode extraction, leased/retrying worker operations, lexical/vector/hybrid search, optional Langfuse tracing, episode retention/deletion, request idempotency, cursor-paginated operation listing, pending-operation cancellation, and process-local API rate limits. New memories receive vectors at write time; Pinecone upserts are idempotent and the SQL store records vector model/dimension metadata. The worker can retry a Pinecone upsert after a crash. A batched operator command backfills old memories or refreshes vectors after a model change. Pinecone stores hosted vectors; local SQLite calculates cosine similarity in Python and is intended only for small development datasets. Prometheus metrics, a provisioned Grafana dashboard, and baseline Prometheus alert rules are included in the local Compose stack. This is still a deployment reference, not a production-ready hosted service: managed secrets, customer credential management, shared rate limits, TLS ingress, backup/restore, alert delivery, and load/security validation remain open.

## 10. Research notes

Provider designs informed the separation of episodes, facts, access patterns, and provenance:

- **Mem0** describes extracting and retrieving salient information from conversations, with graph memory for relationships. [Paper](https://arxiv.org/abs/2504.19413) · [Add-memory API](https://github.com/mem0ai/mem0/blob/main/docs/core-concepts/memory-operations/add.mdx)
- **Zep / Graphiti** stores raw episodes and derives time-aware entities and relationships. [Paper](https://arxiv.org/abs/2501.13956) · [Graphiti docs](https://help.getzep.com/graphiti/getting-started/welcome)
- **Letta** distinguishes prompt-resident memory blocks from on-demand archival memory. [Memory blocks](https://docs.letta.com/v1-sdk/memory/memory-blocks) · [Archival memory](https://docs.letta.com/v1-sdk/memory/archival-memory)
- **LangMem** documents semantic, episodic, and procedural memory, including structured profiles and searchable collections. [Concepts](https://langchain-ai.github.io/langmem/concepts/conceptual_guide/)

These systems use different abstractions; this design borrows patterns, not a vendor's taxonomy as a fixed standard.

## 11. Memory extraction evaluations

`evals/datasets/memory_extraction_v1.jsonl` contains 26 synthetic cases covering stable facts and preferences, multiple facts, procedures, episodic events, updates, irrelevant/one-off content, unsupported inferences, duplicates, prompt injection, and synthetic secret leakage. `python -m evals.run_memory_extraction` calls the selected provider once per case and writes a JSON report under ignored `.local/evaluations/`; the CLI requires an explicit `--confirm-model-calls` flag. On a provider error it stops early, reports unattempted cases separately, and leaves quality metrics unavailable for cases without model output.

The initial scorer checks expected facts by type and phrase, allowing one memory to express multiple expected facts or several memories to express them separately. It reports precision, recall, false positives/negatives, invalid model outputs, provider errors, and forbidden-string hits. Deterministic grading is inexpensive and repeatable when the expected facts are known. Phrase matching can still miss valid paraphrases, so the score is a regression signal and each model change should be reviewed with sample outputs. Add cases when product behavior is clarified; keep the dataset synthetic. A future stage can compare models and add a rubric-based judge for qualities that phrase matching cannot score. This follows the general evaluation workflow of using task-specific examples and computation-based metrics when ground truth is available; [Google's evaluation overview](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/evaluation-overview) describes these metric categories and dataset-first comparisons.

## 12. Semantic retrieval evaluations

`evals/datasets/memory_retrieval_v1.jsonl` contains 12 synthetic cases covering paraphrases, preferences, procedures, event causes, technical facts, user/agent distinctions, and hard negatives. The opt-in runner embeds candidate memories and queries, then reports hit rate at 3, mean reciprocal rank, and precision at 3. Run it with `python -m evals.run_memory_retrieval --confirm-model-calls`; it sends synthetic data to Google and writes a report under ignored `.local/evaluations/`. These metrics compare ranked results to known relevant memories; they are not a substitute for reviewing retrieval quality on representative, consented application data.

## 13. Metrics and alerts

The API exposes Prometheus text-format metrics at `GET /metrics`; the worker exposes metrics on its internal port `8003`. API metrics include completed HTTP requests by method, FastAPI route template, and status code; request duration; and the last readiness probe result. Worker metrics include operation attempt outcome/duration, pending/running queue depth, and a separate failed-operation count. Labels deliberately exclude tenant IDs, user IDs, query text, and other per-request values to avoid leaking data and creating unbounded time series. The `/metrics` scrape endpoint does not count itself.

The optional local Compose stack runs Prometheus to scrape the API and worker, and Grafana to display dashboards. `monitoring/grafana/dashboards/agentic-memory.json` includes request rate, p50/p95 latency, response status rates, latest API readiness result, extraction queue depth, failed operation count, operation outcomes, extraction latency, and a count of firing alerts. Prometheus alert rules cover unavailable API/worker scrape targets, failed operations, elevated HTTP 5xx rate, and sustained p95 latency. The local stack has no notification receiver configured; teams should route alerts through an appropriate PagerDuty, email, or chat integration in their deployment. The readiness gauge reflects the most recent `/ready` call, so production monitoring must actively probe readiness; Prometheus `up` independently reflects scrape availability.

Metrics APIs are for monitoring collectors and dashboards are for people. Both `/metrics` endpoints require dedicated bearer tokens. The local Compose Prometheus config reads them from `.local/metrics-api-token` and `.local/metrics-worker-token`; create those files with the matching values from `MEMORY_METRICS_TOKEN` and `MEMORY_WORKER_METRICS_TOKEN` in `.env`, and keep them private. The worker metrics listener is reachable only on the private Compose network. Prometheus and Grafana ports bind only to loopback. These files do not configure public TLS, managed credentials, backups, or production alert delivery.
