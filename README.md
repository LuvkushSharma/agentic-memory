# Agentic Memory Service

A from-scratch learning project to build a reusable memory service that future agent applications can call.

We are starting with research and architecture, not code. See [the HLD](docs/architecture.md) for the current design questions and proposed first version.

## Learning goals

- Understand what an agent memory service does and how it differs from chat history.
- Build a service that lets an application save useful information and retrieve it later.
- Learn memory extraction, storage, retrieval, correction, deletion, scoping, and evaluation one step at a time.
- Keep the service reusable so our later AgentCore-style platform can call it through an API.

## Current stack

- **Python 3.12 or newer** for the project runtime; we plan to use Python 3.15 if the AI libraries we select support it.
- **FastAPI** for the HTTP API.
- **Uvicorn** to run the API locally.

The workspace currently has Python 3.9.6, which is below the project's target. Install a newer Python before creating the virtual environment. The latest stable release is not always the best project runtime if an AI library has not caught up, so we will verify compatibility as we add dependencies.

## Run locally

From this directory, create and activate an isolated environment, then install the project:

```bash
python3.15 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Start the development server:

```bash
uvicorn agentic_memory.main:app --reload
```

Open `http://127.0.0.1:8000/health` to see the health response, and `http://127.0.0.1:8000/docs` to explore FastAPI's generated API page.

## Starter layout

```text
src/agentic_memory/
├── main.py                 # creates the FastAPI application
└── api/routes/health.py    # small endpoint to confirm the server is running
```

We will add memory, storage, and extraction modules when we reach those concepts, instead of creating empty folders for hypothetical future code.

## Status

Starter API scaffold is in place. Memory behavior, database, model provider, save/search API contract, and sync/async processing remain open design decisions.
