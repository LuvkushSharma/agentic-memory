"""Data model and deterministic ranking metrics for semantic retrieval evals."""

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RetrievalCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    scenario: str
    query: str
    memories: dict[str, str] = Field(min_length=2, max_length=20)
    relevant_memory_ids: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def relevant_ids_exist(self) -> "RetrievalCase":
        if not set(self.relevant_memory_ids).issubset(self.memories):
            raise ValueError("relevant_memory_ids must refer to memories in the case")
        return self


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Embedding vectors must have the same dimension")
    left_norm = sum(value * value for value in left) ** 0.5
    right_norm = sum(value * value for value in right) ** 0.5
    if not left_norm or not right_norm:
        return -1.0
    return sum(a * b for a, b in zip(left, right, strict=True)) / (left_norm * right_norm)


def score_case(
    case: RetrievalCase,
    query_vector: list[float],
    memory_vectors: dict[str, list[float]],
    *,
    k: int = 3,
) -> dict[str, object]:
    ranked = sorted(
        case.memories,
        key=lambda memory_id: cosine_similarity(
            query_vector, memory_vectors[memory_id]
        ),
        reverse=True,
    )
    top_k = ranked[:k]
    first_relevant_rank = next(
        (rank for rank, memory_id in enumerate(ranked, start=1) if memory_id in case.relevant_memory_ids),
        None,
    )
    return {
        "id": case.id,
        "scenario": case.scenario,
        "hit_at_k": any(memory_id in case.relevant_memory_ids for memory_id in top_k),
        "reciprocal_rank": 1.0 / first_relevant_rank if first_relevant_rank else 0.0,
        "precision_at_k": sum(
            memory_id in case.relevant_memory_ids for memory_id in top_k
        )
        / min(k, len(ranked)),
        "ranked_memory_ids": ranked,
    }


def summarize(results: list[dict[str, object]]) -> dict[str, object]:
    count = len(results)
    if count == 0:
        raise ValueError("Cannot summarize an empty retrieval evaluation")
    return {
        "case_count": count,
        "hit_rate_at_k": sum(bool(row["hit_at_k"]) for row in results) / count,
        "mean_reciprocal_rank": sum(float(row["reciprocal_rank"]) for row in results) / count,
        "mean_precision_at_k": sum(float(row["precision_at_k"]) for row in results) / count,
    }
