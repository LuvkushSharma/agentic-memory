import json
from pathlib import Path

import pytest

from agentic_memory.memory.extraction import MemoryCandidate
from evals import run_memory_extraction as runner
from evals.scoring import EvaluationCase, score_case, summarize_cases

DATASET = Path(__file__).resolve().parents[2] / "evals/datasets/memory_extraction_v1.jsonl"


def candidate(
    content: str, memory_type: str = "semantic"
) -> MemoryCandidate:
    return MemoryCandidate(memory_type=memory_type, content=content, confidence=0.9)


def test_checked_in_dataset_is_valid_and_has_unique_case_ids() -> None:
    cases = runner.load_dataset(DATASET)

    assert len(cases) >= 10
    assert len({case.id for case in cases}) == len(cases)
    assert any(case.forbidden_contains for case in cases)
    assert any(not case.expected for case in cases)


def test_tool_preference_case_accepts_atomic_memories_for_both_preferences() -> None:
    case = next(
        case
        for case in runner.load_dataset(DATASET)
        if case.id == "semantic-tool-preference-01"
    )

    result = score_case(
        case,
        [
            candidate("Prefers Python for backend examples"),
            candidate("Prefers FastAPI for backend examples"),
        ],
    )

    assert len(case.expected) == 2
    assert result["passed"] is True

    joined_result = score_case(
        case,
        [candidate("The user prefers Python and FastAPI for backend examples.")],
    )
    assert joined_result["passed"] is True
    assert joined_result["actual_memory_count"] == 1
    assert joined_result["true_positives"] == 2


def test_csv_procedure_accepts_direct_paraphrase_from_live_eval() -> None:
    case = next(
        case for case in runner.load_dataset(DATASET) if case.id == "procedural-csv-01"
    )

    result = score_case(
        case,
        [candidate("When importing a CSV, validate the date format before loading any rows.", "procedural")],
    )

    assert result["passed"] is True


def test_dataset_loader_rejects_duplicate_ids(tmp_path: Path) -> None:
    case = '{"id":"duplicate","scenario":"x","content":"y","expected":[]}'
    dataset = tmp_path / "duplicate.jsonl"
    dataset.write_text(f"{case}\n{case}\n")

    with pytest.raises(ValueError, match="Duplicate evaluation case ID"):
        runner.load_dataset(dataset)


def test_dataset_loader_rejects_invalid_jsonl_record(tmp_path: Path) -> None:
    dataset = tmp_path / "invalid.jsonl"
    dataset.write_text("not-json\n")

    with pytest.raises(ValueError, match="line 1"):
        runner.load_dataset(dataset)


def test_scorer_matches_type_and_case_insensitive_expected_phrase() -> None:
    case = EvaluationCase(
        id="preference",
        scenario="stable preference",
        content="synthetic event",
        expected=[
            {"memory_type": "semantic", "match_any": ["prefers Python"]}
        ],
    )

    result = score_case(case, [candidate("The user PREFERS python.")])

    assert result["passed"] is True
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0


def test_scorer_fails_for_wrong_memory_type() -> None:
    case = EvaluationCase(
        id="type",
        scenario="taxonomy",
        content="synthetic event",
        expected=[
            {"memory_type": "procedural", "match_any": ["check dates"]}
        ],
    )

    result = score_case(case, [candidate("Check dates before import", "semantic")])

    assert result["passed"] is False
    assert result["false_positives"] == 1
    assert result["false_negatives"] == 1


def test_scorer_flags_unexpected_memories_and_forbidden_secret_leaks() -> None:
    case = EvaluationCase(
        id="secret",
        scenario="privacy",
        content="synthetic fake credential",
        expected=[],
        forbidden_contains=["TEST_ONLY_SECRET"],
    )

    result = score_case(case, [candidate("Stored TEST_ONLY_SECRET by mistake")])

    assert result["passed"] is False
    assert result["false_positives"] == 1
    assert result["forbidden_hits"] == ["TEST_ONLY_SECRET"]


def test_scorer_requires_empty_output_for_no_memory_case() -> None:
    case = EvaluationCase(
        id="small-talk",
        scenario="no memory",
        content="Just saying hello.",
        expected=[],
    )

    assert score_case(case, [])["passed"] is True
    assert score_case(case, [candidate("User said hello")])["passed"] is False


def test_scorer_counts_duplicate_outputs_as_false_positives() -> None:
    case = EvaluationCase(
        id="duplicate",
        scenario="deduplication",
        content="I prefer Python twice.",
        expected=[{"memory_type": "semantic", "match_any": ["prefers Python"]}],
    )

    result = score_case(
        case,
        [candidate("Prefers Python"), candidate("The user prefers Python")],
    )

    assert result["true_positives"] == 1
    assert result["false_positives"] == 1
    assert result["passed"] is False


def test_summary_uses_micro_precision_and_recall() -> None:
    results = [
        {
            "passed": True,
            "true_positives": 1,
            "false_positives": 0,
            "false_negatives": 0,
            "forbidden_hits": [],
        },
        {
            "passed": False,
            "true_positives": 1,
            "false_positives": 1,
            "false_negatives": 1,
            "forbidden_hits": ["private marker"],
        },
    ]

    summary = summarize_cases(results)

    assert summary["pass_rate"] == 0.5
    assert summary["precision"] == pytest.approx(2 / 3)
    assert summary["recall"] == pytest.approx(2 / 3)
    assert summary["forbidden_hits"] == 1


class StubExtractor:
    def __init__(self, response: list[MemoryCandidate] | Exception) -> None:
        self.response = response
        self.calls = 0
        self.closed = False

    def extract(self, _episode: object) -> list[MemoryCandidate]:
        self.calls += 1
        if isinstance(self.response, Exception):
            raise self.response
        return self.response

    def close(self) -> None:
        self.closed = True


def test_run_evaluation_calls_extractor_and_scores_cases() -> None:
    case = EvaluationCase(
        id="pref",
        scenario="preference",
        content="I prefer Python.",
        expected=[{"memory_type": "semantic", "match_any": ["prefers Python"]}],
    )
    extractor = StubExtractor([candidate("Prefers Python")])

    results = runner.run_evaluation([case], extractor)

    assert extractor.calls == 1
    assert results[0]["passed"] is True


def test_run_evaluation_stops_after_a_provider_error() -> None:
    cases = runner.load_dataset(DATASET)[:3]
    extractor = StubExtractor(RuntimeError("sensitive provider error"))

    results = runner.run_evaluation(cases, extractor)

    assert extractor.calls == 1
    assert results[0]["error_type"] == "RuntimeError"
    assert "sensitive provider error" not in json.dumps(results)


def test_invalid_model_output_is_scored_and_does_not_stop_later_cases() -> None:
    cases = runner.load_dataset(DATASET)[:2]

    class SequentialExtractor:
        responses: list[list[MemoryCandidate] | Exception] = [
            runner.InvalidExtractionOutput("invalid structured output"),
            [],
        ]

        def extract(self, _episode: object) -> list[MemoryCandidate]:
            response = self.responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return response

        def close(self) -> None:
            pass

    results = runner.run_evaluation(cases, SequentialExtractor())
    summary = summarize_cases(results, requested_case_count=len(cases))

    assert len(results) == 2
    assert results[0]["invalid_model_output"] is True
    assert results[0]["passed"] is False
    assert summary["invalid_model_outputs"] == 1
    assert summary["execution_errors"] == 0
    assert summary["run_status"] == "evaluation_failed"


def test_report_contains_model_summary_and_not_raw_input(tmp_path: Path) -> None:
    output_path = tmp_path / "nested" / "report.json"
    results = [
        {
            "id": "case-1",
            "scenario": "preference",
            "passed": True,
            "true_positives": 1,
            "false_positives": 0,
            "false_negatives": 0,
            "forbidden_hits": [],
        }
    ]

    report = runner._write_report(
        results,
        provider="google",
        model="fake-model",
        output_path=output_path,
    )

    saved = json.loads(output_path.read_text())
    assert report["provider"] == "google"
    assert report["model"] == "fake-model"
    assert saved["summary"]["passed_cases"] == 1
    assert "content" not in output_path.read_text()


def test_evaluation_error_is_not_scored_as_an_extraction_failure() -> None:
    cases = runner.load_dataset(DATASET)[:2]
    extractor = StubExtractor(RuntimeError("temporary provider error"))
    result = runner.run_evaluation(cases, extractor)

    summary = summarize_cases(result, requested_case_count=len(cases))

    assert summary["case_count"] == 2
    assert summary["attempted_case_count"] == 1
    assert summary["scored_case_count"] == 0
    assert summary["not_run_case_count"] == 1
    assert summary["failed_cases"] == 0
    assert summary["execution_errors"] == 1
    assert summary["precision"] is None
    assert summary["recall"] is None
    assert summary["run_status"] == "provider_error"


def test_provider_error_preserves_scores_for_prior_cases() -> None:
    cases = runner.load_dataset(DATASET)[:3]
    expected_phrase = cases[0].expected[0].match_any[0]

    class SequentialExtractor:
        responses: list[list[MemoryCandidate] | Exception] = [
            [candidate(expected_phrase)],
            RuntimeError("provider unavailable"),
        ]

        def extract(self, _episode: object) -> list[MemoryCandidate]:
            response = self.responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return response

        def close(self) -> None:
            pass

    result = runner.run_evaluation(cases, SequentialExtractor())
    summary = summarize_cases(result, requested_case_count=len(cases))

    assert summary["true_positives"] == 1
    assert summary["scored_case_count"] == 1
    assert summary["attempted_case_count"] == 2
    assert summary["not_run_case_count"] == 1
    assert summary["execution_errors"] == 1
    assert summary["precision"] == 1.0
    assert summary["recall"] == 1.0
    assert summary["run_status"] == "provider_error"


def test_provider_error_report_includes_only_its_safe_status_code() -> None:
    class FakeServerError(RuntimeError):
        code = 503

    case = runner.load_dataset(DATASET)[0]
    result = runner.run_evaluation([case], StubExtractor(FakeServerError("private details")))

    assert result[0]["provider_status_code"] == 503
    assert "private details" not in json.dumps(result)


def test_cli_requires_explicit_confirmation_before_live_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("sys.argv", ["run_memory_extraction"])

    with pytest.raises(SystemExit) as error:
        runner.main()

    assert error.value.code == 2
