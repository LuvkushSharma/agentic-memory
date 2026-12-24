from agentic_memory.memory.retrieval import _cosine_similarity


def test_cosine_similarity_orders_aligned_vectors() -> None:
    assert _cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert _cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0
    assert _cosine_similarity([1.0], [1.0, 0.0]) == -1.0
