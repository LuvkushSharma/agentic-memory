"""Exercise the complete episode → worker → vector → semantic-search flow."""

import hashlib
import re

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from agentic_memory.api.routes import memories as memory_routes
from agentic_memory import worker
from agentic_memory.memory.extraction import MemoryCandidate
from agentic_memory.models import Memory, MemoryEmbedding, Operation


class FlowEmbeddingProvider:
    model = "flow-test-embedding"
    dimensions = 768
    synonyms = {"likes": "prefer", "prefers": "prefer", "favors": "prefer"}

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in re.findall(r"[a-z]+", text.casefold()):
            token = self.synonyms.get(token, token)
            index = int.from_bytes(hashlib.blake2s(token.encode(), digest_size=4).digest(), "big") % self.dimensions
            vector[index] += 1.0
        norm = sum(value * value for value in vector) ** 0.5
        return [value / norm for value in vector] if norm else vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def close(self) -> None:
        pass


class FlowExtractor:
    def extract(self, episode) -> list[MemoryCandidate]:  # type: ignore[no-untyped-def]
        assert "prefer Python" in episode.content
        return [
            MemoryCandidate(
                memory_type="semantic",
                content="The user prefers Python for backend development.",
                confidence=0.95,
            )
        ]

    def close(self) -> None:
        pass


def test_episode_worker_embedding_and_semantic_search_end_to_end(
    client: TestClient,
    database: sessionmaker[Session],
    monkeypatch,
) -> None:  # type: ignore[no-untyped-def]
    embeddings = FlowEmbeddingProvider()
    monkeypatch.setattr(worker, "SessionFactory", database)
    monkeypatch.setattr(
        memory_routes, "embedding_provider_dependency", lambda: embeddings
    )

    accepted = client.post(
        "/v1/episodes",
        json={
            "scope": {"user_id": "flow-user", "agent_id": "flow-agent"},
            "source": "synthetic-flow-test",
            "content": "Please remember that I prefer Python for backend development.",
        },
        headers={"Idempotency-Key": "full-flow-test-1"},
    )
    assert accepted.status_code == 202
    episode_operation = accepted.json()

    processed = worker.process_one_operation(FlowExtractor(), embeddings)
    operation_response = client.get(
        f"/v1/operations/{episode_operation['operation_id']}"
    )

    assert processed is True
    assert operation_response.status_code == 200
    assert operation_response.json()["status"] == "succeeded"
    with database() as session:
        memory = session.scalar(select(Memory))
        assert memory is not None
        assert memory.episode_id == episode_operation["episode_id"]
        vector = session.get(MemoryEmbedding, memory.id)
        assert vector is not None
        assert vector.model == embeddings.model
        assert vector.dimensions == 768
        assert len(vector.embedding) == 768

    found = client.post(
        "/v1/memories/search",
        json={
            "scope": {"user_id": "flow-user", "agent_id": "flow-agent"},
            "query": "I like Python",
            "mode": "semantic",
            "limit": 5,
        },
    )
    assert found.status_code == 200
    result = found.json()
    assert result["retrieval_method"] == "semantic"
    assert len(result["results"]) == 1
    assert result["results"][0]["id"] == memory.id
