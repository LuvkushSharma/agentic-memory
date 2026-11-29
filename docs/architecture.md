# Agentic Memory Service — High-Level Design (Draft)

**Status:** Early research draft; Python/FastAPI selected for the first API scaffold; storage and memory design choices remain open.  
**Audience:** Learner building their first memory service.

## Current implementation decision

For the service API and learning project, we will use **Python with FastAPI**. FastAPI builds on Python type annotations and Pydantic models to validate request data and generate OpenAPI documentation. This gives us a clear, inspectable HTTP boundary for future apps to call. This is a decision about the first service framework; it does not decide the database, extraction model, or background-job design.

The project supports **Python 3.12+**. The workspace's current `python3` is 3.9.6, so its environment needs a newer Python before dependencies can be installed. The learner asked to install the latest stable Python; as of 2026-11-29, that is Python 3.15.2. We can use it if the AI libraries we choose support it; otherwise, use a supported 3.14 release for this project. The Python requirement stays broad enough to allow either.

Sources: [FastAPI type hints and Pydantic](https://fastapi.tiangolo.com/python-types/), [FastAPI request bodies and generated docs](https://fastapi.tiangolo.com/tutorial/body/), [FastAPI applications with multiple files](https://fastapi.tiangolo.com/tutorial/bigger-applications/).

## 1. What are we building?

A separate service that an application can ask to remember useful information and later find relevant information again. Our future AgentCore-style platform will be one such application.

Think of it as a notebook with two smart abilities:

1. When an app sends a conversation, the service can pick out information that may be useful later.
2. When the app asks a question later, the service can find memories related to that question.

The service should eventually let its caller inspect, correct, and delete memories too. We will design these behaviors before implementing them.

## 2. What did provider research show?

### Mem0

Mem0 documents both a managed Platform and a self-hosted/open-source library. Its integration model includes operations to add memories and search them later. The hosted Platform's current add flow can process extraction asynchronously and return an event ID that the caller can check. Its open-source library can be called directly from an application. This shows that an API/SDK boundary is a practical integration pattern; a separate streaming platform is not required just to connect an app to memory.

Sources: [Mem0 add-memory guide](https://github.com/mem0ai/mem0/blob/main/docs/core-concepts/memory-operations/add.mdx), [Mem0 add API reference](https://github.com/mem0ai/mem0/blob/main/docs/api-reference/memory/add-memories.mdx).

### Letta

Letta documents at least two different memory behaviors: memory blocks that are kept in the agent's prompt, and archival memory that the agent searches when needed. This is a reminder that "memory" does not have to mean one storage type or one retrieval pattern. Our standalone service will focus first on reusable save-and-retrieve behavior, then we can decide whether other styles belong in scope.

Sources: [Letta memory blocks](https://docs.letta.com/v1-sdk/memory/memory-blocks), [Letta archival memory](https://docs.letta.com/v1-sdk/memory/archival-memory).

## 3. How memory categories are used

There is no single industry-wide set of memory buckets that every product implements the same way. Recent surveys describe memory along several dimensions, including cognitive mechanism (episodic, semantic, working, procedural, etc.), storage location, and whose memory it is (user or agent). Products choose structures that fit their agent and retrieval needs. A category says what a memory is for; it does **not** by itself require a separate database. [Survey of foundation-agent memory](https://arxiv.org/abs/2602.06052)

| Category | Beginner-friendly meaning | Example | Common use |
| --- | --- | --- | --- |
| Working / short-term | What the agent needs for the task happening right now | Current question, tool result, current plan | Kept in the active conversation or agent state; usually not a permanent user memory |
| Episodic | A specific thing that happened, with its time and situation | “On Tuesday we tried the CSV import; it failed because the date column was malformed.” | Recall a past event, decision, attempt, or outcome; keep its source and time |
| Semantic / factual | A fact or relationship that can be reused without replaying the event | “The user prefers Python”; “Project Atlas uses Postgres” | Personalization and factual recall; may need source, confidence, and when it was true |
| Procedural | A useful way of doing a task | “For this learner, explain recursion with a concrete analogy, then trace a small example.” | Reuse a successful method or behavior rule |

These categories can overlap. An episode (“the user corrected the explanation on Nov 28”) can support a semantic preference (“the user wants source-backed comparisons before design decisions”) or a procedural lesson (“research existing patterns before proposing an architecture”). That transformation is often called consolidation or promotion. We should only do it when it adds value; it should not erase the original evidence automatically.

### How selected products represent this

| System | What its docs/papers emphasize | What we can learn |
| --- | --- | --- |
| Mem0 | Extracts and retrieves salient information from conversations; offers vector-style memory and a graph variant for relations. Its current materials discuss extraction, multi-signal search, entities, and temporal reasoning. | A memory layer can extract small reusable items and rank them using more than one signal. Product version and hosted/OSS behavior matter, so verify specifics at implementation time. |
| Zep / Graphiti | Keeps raw input as episodic nodes and derives entity nodes and relationship edges, with timestamps/validity so changing facts can be represented over time. | Keeping the original episode and linking derived facts to it helps answer “what do we believe now?” and “where did that belief come from?” |
| Letta | Keeps selected memory blocks visible in the agent prompt and offers archival memory that the agent queries when needed. | Memory can be divided by access pattern: always-in-context versus search-on-demand, rather than only by semantic category. |
| LangMem | Explicitly describes semantic, episodic, and procedural memory; within semantic memory it distinguishes editable structured profiles from collections of searchable records. | A user's current profile and a growing set of historical facts are different jobs and may need different update/retrieval behavior. |

Sources: [Mem0 paper](https://arxiv.org/abs/2504.19413), [Zep paper](https://arxiv.org/abs/2501.13956), [Graphiti documentation](https://help.getzep.com/graphiti/getting-started/welcome), [LangMem concepts](https://langchain-ai.github.io/langmem/concepts/conceptual_guide/), plus the Letta docs linked above. Benchmark numbers in vendor papers and marketing pages are claims under their stated test setup, not guarantees for our future system.

## 4. A useful starting model for our service

The evidence suggests separating **meaning** from **storage plumbing**:

- Keep the category/type on each memory so callers can ask for, filter, and evaluate the kinds they need.
- Keep a source link and timestamps so a derived fact can be traced back to the conversation or event that supported it.
- Treat user/agent/project/session scope as a separate field from memory type. “Who can see this?” and “what kind of thing is this?” are different questions.
- Start with one service and a simple persistence layer. Do not create a database per category unless real usage or scale requires it.
- Keep active working context in the agent/runtime for now; the durable service should focus first on memories that need to survive beyond the current request/session.
- Consider raw episodes plus derived semantic facts as a strong design candidate. Decide how much raw conversation to retain only after discussing privacy, user control, and storage cost.
- Treat procedural memory as a later experiment. Store observable successful methods, not private hidden chain-of-thought.

This is a proposed direction informed by provider patterns, not a final schema. We will test it with examples before choosing fields or databases.

## 5. Real-time does not mean Kafka

An app can call a normal web API during a conversation and get a response immediately. That is already an online, interactive integration. Kafka or another queue/event stream is a separate option for moving lots of events between services, buffering work, or letting components process independently. It adds infrastructure and concepts, so we should only add it if our requirements call for it.

There are two separate decisions:

- **How does the app talk to the memory service?** Likely a request/response API for our first version, with an SDK later if helpful.
- **How does the memory service process a save?** It might finish before replying (synchronous), or accept the request and finish later (asynchronous/background job).

An API can support either processing style. We must not confuse "real-time app interaction" with "every internal operation is synchronous."

## 6. Example interaction

Suppose an app is chatting with a user who says, "I prefer vegetarian meals." Later, the user asks for dinner ideas.

1. The app sends the conversation turn and a user/session identifier to the memory service.
2. The service decides whether there is something durable and useful to keep.
3. The service stores the resulting memory, with enough identity information to keep users' memories separate.
4. Later, the app asks the service for memories relevant to "Suggest a dinner."
5. The service returns relevant memories, and the app decides whether to include them in the agent's prompt.

```mermaid
sequenceDiagram
    participant App as Agent application
    participant Memory as Our memory service
    participant Store as Memory storage
    App->>Memory: Save conversation turn + user/session scope
    Memory->>Memory: Decide what may be worth remembering
    Memory->>Store: Persist selected memory
    Memory-->>App: Saved result (or accepted job status)
    App->>Memory: Search for memories relevant to the new request
    Memory->>Store: Find matching memories
    Store-->>Memory: Candidate memories
    Memory-->>App: Relevant memories
    App->>App: Add selected memories to agent context
```

This is a learning picture, not a final protocol. In particular, whether save waits for extraction/storage or returns a job status is undecided.

## 7. Initial scope

The first useful version should answer these questions with a small working system:

- Can an app save a memory for a particular user?
- Can that app later search and retrieve it?
- Can we see why the memory was saved and where it came from?
- Can a memory be corrected or deleted?
- Can two users' memories stay isolated?

Memory categories such as preferences, facts, and episodes are candidates to investigate. We should not force every memory into a complicated taxonomy before examples show what is useful.

## 8. Processing choices to study before implementation

| Choice | Simple first option | When another option may help |
| --- | --- | --- |
| App integration | HTTP API request/response | SDK wrapper can make a stable API easier to use from a language |
| Save processing | Finish save and return the result | Background job helps if extraction is slow or callers should not wait |
| Internal queue | No separate broker | Add a queue if durable buffering, retries, throughput, or independent workers justify it |
| Retrieval | Explicit search request before the model call | Agent/tool-driven retrieval may fit systems where the agent chooses when to search |

These are investigation prompts, not final decisions. We will look at latency, correctness, learning value, operational complexity, and cost before locking the design.

## 9. Still open

- Which language and web framework should we learn with?
- Which model/provider will extract candidate memories?
- What should the first storage backend be?
- Which exact API requests and responses should callers use?
- Should the first save operation be synchronous or asynchronous?
- What memory types and lifecycle rules do we actually need?
- How will we measure whether a memory was worth saving and whether search found the right one?

## 10. Next learning steps

1. Walk through the diagrams and vocabulary together, correcting anything that feels unclear.
2. Compare Mem0's two deployment options and Letta's two memory behaviors in more detail.
3. Choose the smallest first use case and write down requirements in plain language.
4. Only then choose a language, API shape, and first storage approach.
5. Build a tiny vertical slice: save one memory and retrieve it later. Add extraction and other capabilities gradually.
