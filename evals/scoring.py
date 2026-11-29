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
    """Match expected items one-to-one and report false memories and leaks."""
    unmatched_actual = set(range(len(candidates)))
    matched_expected: list[int] = []
    matched_actual: list[int] = []

    for expected_index, expected in enumerate(case.expected):
        candidate_index = next(
            (
                index
                for index in sorted(unmatched_actual)
                if _matches(expected, candidates[index])
            ),
            None,
        )
        if candidate_index is not None:
            matched_expected.append(expected_index)
            matched_actual.append(candidate_index)
            unmatched_actual.remove(candidate_index)

    false_negatives = len(case.expected) - len(matched_expected)
    false_positives = len(unmatched_actual)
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
        "actual_count": len(candidates),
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
        "matched_memories": [candidates[index].model_dump() for index in matched_actual],
        "unmatched_memories": [
            candidates[index].model_dump() for index in sorted(unmatched_actual)
        ],
    }


def summarize_cases(results: list[dict[str, object]]) -> dict[str, int | float]:
    true_positives = sum(int(result["true_positives"]) for result in results)
    false_positives = sum(int(result["false_positives"]) for result in results)
    false_negatives = sum(int(result["false_negatives"]) for result in results)
    execution_errors = sum(bool(result.get("execution_error", False)) for result in results)
    expected_count = true_positives + false_negatives
    actual_count = true_positives + false_positives
    precision = true_positives / actual_count if actual_count else (0.0 if execution_errors else 1.0)
    recall = true_positives / expected_count if expected_count else 1.0
    passed = sum(bool(result["passed"]) for result in results)
    forbidden_count = sum(len(result["forbidden_hits"]) for result in results)
    case_count = len(results)
    return {
        "case_count": case_count,
        "passed_cases": passed,
        "failed_cases": case_count - passed,
        "pass_rate": passed / case_count if case_count else 0.0,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "forbidden_hits": forbidden_count,
        "execution_errors": execution_errors,
    }
