"""Deterministic scoring for the memory extraction golden dataset."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from agentic_memory.memory.extraction import MemoryCandidate

MemoryType = Literal["episodic", "semantic", "procedural"]


class ExpectedMemory(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    memory_type: MemoryType
    match_any: list[str] = Field(min_length=1)


class EvaluationCase(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str = Field(min_length=1)
    scenario: str = Field(min_length=1)
    source: str = Field(default="conversation", min_length=1, max_length=64)
    content: str = Field(min_length=1, max_length=50_000)
    expected: list[ExpectedMemory]
    forbidden_contains: list[str] = Field(default_factory=list)


def _normalize(value: str) -> str:
    return " ".join(value.casefold().split())


def _matches(expected: ExpectedMemory, actual: MemoryCandidate) -> bool:
    if expected.memory_type != actual.memory_type:
        return False
    actual_text = _normalize(actual.content)
    return any(_normalize(phrase) in actual_text for phrase in expected.match_any)


def score_case(
    case: EvaluationCase, candidates: list[MemoryCandidate]
) -> dict[str, object]:
    """Score expected facts independent of whether the model joins or splits them."""
    matches_by_candidate = [
        [
            expected_index
            for expected_index, expected in enumerate(case.expected)
            if _matches(expected, candidate)
        ]
        for candidate in candidates
    ]
    matched_expected = {
        expected_index
        for matched_indexes in matches_by_candidate
        for expected_index in matched_indexes
    }
    matched_actual = {
        index for index, matched_indexes in enumerate(matches_by_candidate) if matched_indexes
    }
    false_negatives = len(case.expected) - len(matched_expected)
    matched_fact_outputs = sum(len(indexes) for indexes in matches_by_candidate)
    duplicate_fact_outputs = matched_fact_outputs - len(matched_expected)
    unmatched_actual = set(range(len(candidates))) - matched_actual
    false_positives = duplicate_fact_outputs + len(unmatched_actual)
    forbidden_hits = [
        phrase
        for phrase in case.forbidden_contains
        if any(_normalize(phrase) in _normalize(candidate.content) for candidate in candidates)
    ]
    true_positives = len(matched_expected)
    precision_denominator = true_positives + false_positives
    recall_denominator = true_positives + false_negatives
    precision = (
        true_positives / precision_denominator
        if precision_denominator
        else 1.0
    )
    recall = true_positives / recall_denominator if recall_denominator else 1.0

    return {
        "id": case.id,
        "scenario": case.scenario,
        "passed": false_negatives == 0 and false_positives == 0 and not forbidden_hits,
        "expected_count": len(case.expected),
        "actual_count": len(case.expected) - false_negatives + false_positives,
        "actual_memory_count": len(candidates),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "forbidden_hits": forbidden_hits,
        "missed_expectations": [
            case.expected[index].model_dump()
            for index in range(len(case.expected))
            if index not in matched_expected
        ],
        "matched_memories": [candidates[index].model_dump() for index in sorted(matched_actual)],
        "unmatched_memories": [
            candidates[index].model_dump() for index in sorted(unmatched_actual)
        ],
    }


def summarize_cases(
    results: list[dict[str, object]], requested_case_count: int | None = None
) -> dict[str, int | float | str | None]:
    scored_results = [
        result for result in results if not bool(result.get("execution_error", False))
    ]
    true_positives = sum(int(result["true_positives"]) for result in scored_results)
    false_positives = sum(int(result["false_positives"]) for result in scored_results)
    false_negatives = sum(int(result["false_negatives"]) for result in scored_results)
    execution_errors = sum(bool(result.get("execution_error", False)) for result in results)
    invalid_model_outputs = sum(
        bool(result.get("invalid_model_output", False)) for result in scored_results
    )
    expected_count = true_positives + false_negatives
    actual_count = true_positives + false_positives
    if scored_results:
        precision = (
            true_positives / actual_count
            if actual_count
            else (1.0 if false_negatives == 0 else 0.0)
        )
        recall = true_positives / expected_count if expected_count else 1.0
    else:
        precision = None
        recall = None
    passed = sum(bool(result["passed"]) for result in scored_results)
    failed = len(scored_results) - passed
    forbidden_count = sum(len(result["forbidden_hits"]) for result in scored_results)
    attempted_case_count = len(results)
    case_count = (
        requested_case_count
        if requested_case_count is not None
        else attempted_case_count
    )
    not_run = max(0, case_count - attempted_case_count)
    if execution_errors:
        run_status = "provider_error"
    elif failed or not_run:
        run_status = "evaluation_failed"
    else:
        run_status = "passed"
    return {
        "case_count": case_count,
        "attempted_case_count": attempted_case_count,
        "scored_case_count": len(scored_results),
        "not_run_case_count": not_run,
        "passed_cases": passed,
        "failed_cases": failed,
        "pass_rate": passed / len(scored_results) if scored_results else None,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "forbidden_hits": forbidden_count,
        "execution_errors": execution_errors,
        "invalid_model_outputs": invalid_model_outputs,
        "run_status": run_status,
    }
