import pytest

from evals.retrieval import RetrievalCase, cosine_similarity, score_case, summarize
from evals.run_memory_retrieval import DEFAULT_DATASET, load_dataset


def test_dataset_has_unique_valid_cases_and_enough_retrieval_scenarios() -> None:
    cases = load_dataset(DEFAULT_DATASET)

    assert len(cases) >= 10
    assert len({case.id for case in cases}) == len(cases)


def test_scoring_reports_hit_reciprocal_rank_and_precision_at_k() -> None:
    case = RetrievalCase(
        id="ranking",
        scenario="ranking",
        query="test",
        memories={"wrong": "wrong", "right": "right", "also_right": "also right"},
        relevant_memory_ids=["right", "also_right"],
    )
    results = score_case(
        case,
        [1.0, 0.0],
        {"wrong": [0.0, 1.0], "right": [1.0, 0.0], "also_right": [0.8, 0.2]},
        k=2,
    )

    assert results["hit_at_k"] is True
    assert results["reciprocal_rank"] == 1.0
    assert results["precision_at_k"] == 1.0


def test_cosine_similarity_requires_matching_dimensions() -> None:
    with pytest.raises(ValueError, match="same dimension"):
        cosine_similarity([1.0], [1.0, 0.0])


def test_retrieval_summary_averages_case_metrics() -> None:
    summary = summarize(
        [
            {"hit_at_k": True, "reciprocal_rank": 1.0, "precision_at_k": 1 / 3},
            {"hit_at_k": False, "reciprocal_rank": 0.0, "precision_at_k": 0.0},
        ]
    )

    assert summary == {
        "case_count": 2,
        "hit_rate_at_k": 0.5,
        "mean_reciprocal_rank": 0.5,
        "mean_precision_at_k": pytest.approx(1 / 6),
    }
