---
name: agentic-memory
description: 'Work on this Agentic Memory service: explain its architecture, implement or review backend features, understand vector retrieval, and prepare a small hosted demo. Do not use for the separate future agent-builder or GraphRAG projects.'
---

# Agentic Memory

Use this skill when changing or explaining the `agentic-memory` repository.

## Keep the project boundaries clear

- This repository is a reusable memory service. A future agent-builder will call it through the API.
- Agent loops, tool calling, MCP, Neo4j, and GraphRAG are later projects; do not add them here without a specific request.
- The owner is learning these ideas from the beginning. Explain choices in plain language, one step at a time, and connect code to the running flow.
- Read the current [README](../../../README.md), [architecture](../../../docs/architecture.md), and [AGENTS.md](../../../AGENTS.md) before changing design or public API behavior. These are the maintained source of truth; update them when implementation changes.

## Current memory design

- An **Episode** is the saved source event. An **Operation** is the worker's durable task ticket for processing it. A **Memory** is a smaller reusable item extracted from the episode and linked back to its source.
- The three implemented long-term memory types are `episodic`, `semantic`, and `procedural`. Facts and preferences are examples of `semantic`; they are not additional enum values. Current working conversation/task context belongs to the calling agent, not this service.
- The service does not use a separate vector-database product. PostgreSQL plus the `pgvector` extension stores vectors in `memory_embeddings` and searches them with cosine distance/HNSW. Local SQLite stores vectors as JSON and compares them in Python for small development datasets.
- The extraction LLM and embedding model are separate choices. The current embedding adapter uses Google Gemini Embedding at 768 dimensions, even when extraction uses OpenRouter.
- Episode flow: API authenticates the tenant, stores the episode and pending operation, then returns. The worker claims the operation, asks the configured LLM for typed memory candidates, embeds those candidates, and saves memories plus vectors. Search embeds the query, applies tenant/scope filters, runs lexical and/or vector ranking, and returns ranked memories with provenance.

## Safe and useful work habits

- Keep `.env` private: do not print, copy into docs, commit, or overwrite it. Use only synthetic examples in tests and live-provider checks.
- The default test suite must stay offline and use fake providers. Make any external model call explicit and limited; state which synthetic text leaves the machine and whether a provider may charge or rate-limit it.
- Prefer isolated temporary databases for full-flow verification. Do not alter the user's local SQLite database when a temporary database can prove the same behavior.
- Before recommending a host, check its current official documentation. The owner's deployment goal is a low-cost/free hobby demo on Render or a similar web host; EC2 and Kubernetes are out of scope. Consider storage persistence, cold starts, and where the separate worker can run before choosing a design.
- Follow repository guidance for tests, migrations, Conventional Commits, and pushes. Do not claim the deployment is production-ready based only on unit tests or a local Compose configuration.
