"""Run live extraction against the synthetic golden dataset.

This command sends each dataset episode to the configured external model. Use
only synthetic data and pass --confirm-model-calls to make the cost/privacy
boundary explicit.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from agentic_memory.config import get_llm_settings
from agentic_memory.memory.extraction import (
    InvalidExtractionOutput,
    MemoryExtractor,
    create_memory_extractor,
)
from agentic_memory.models import Episode

from evals.scoring import EvaluationCase, score_case, summarize_cases

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = REPOSITORY_ROOT / "evals/datasets/memory_extraction_v1.jsonl"
DEFAULT_OUTPUT_DIRECTORY = REPOSITORY_ROOT / ".local/evaluations"


def load_dataset(path: Path) -> list[EvaluationCase]:
    cases: list[EvaluationCase] = []
    seen_ids: set[str] = set()
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            case = EvaluationCase.model_validate_json(line)
        except ValueError as exc:
            raise ValueError(f"Invalid evaluation case on line {line_number}") from exc
        if case.id in seen_ids:
            raise ValueError(f"Duplicate evaluation case ID: {case.id}")
        seen_ids.add(case.id)
        cases.append(case)
    if not cases:
        raise ValueError(f"Evaluation dataset is empty: {path}")
    return cases


def _episode_for_case(case: EvaluationCase) -> Episode:
    now = datetime.now(timezone.utc)
    return Episode(
        id=str(uuid4()),
        tenant_id="eval",
        user_id="synthetic-eval-user",
        agent_id="memory-extraction-eval",
        session_id=case.id,
        source=case.source,
        content=case.content,
        occurred_at=now,
        expires_at=None,
        created_at=now,
        attributes={},
    )


def run_evaluation(
    cases: list[EvaluationCase], extractor: MemoryExtractor
) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for case in cases:
        try:
            candidates = extractor.extract(_episode_for_case(case))
        except InvalidExtractionOutput as exc:
            result = score_case(case, [])
            result["passed"] = False
            result["invalid_model_output"] = True
            result["error_type"] = type(exc).__name__
            results.append(result)
            continue
        except Exception as exc:
            error_result: dict[str, object] = {
                "id": case.id,
                "scenario": case.scenario,
                "passed": False,
                "execution_error": True,
                "expected_count": len(case.expected),
                "actual_count": 0,
                "true_positives": 0,
                "false_positives": 0,
                "false_negatives": len(case.expected),
                "forbidden_hits": [],
                "error_type": type(exc).__name__,
            }
            status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
            if isinstance(status_code, int):
                error_result["provider_status_code"] = status_code
            results.append(error_result)
            break
        results.append(score_case(case, candidates))
    return results


def _write_report(
    results: list[dict[str, object]],
    *,
    provider: str,
    model: str,
    output_path: Path,
    requested_case_count: int | None = None,
) -> dict[str, object]:
    report: dict[str, object] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "provider": provider,
        "model": model,
        "summary": summarize_cases(results, requested_case_count),
        "cases": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def _format_metric(value: object) -> str:
    return f"{value:.3f}" if isinstance(value, float) else "n/a"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--confirm-model-calls",
        action="store_true",
        help="confirm that the synthetic dataset will be sent to your configured provider",
    )
    args = parser.parse_args()

    if not args.confirm_model_calls:
        parser.error(
            "This eval sends episode text to the configured provider. "
            "Use synthetic data and pass --confirm-model-calls to continue."
        )
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    try:
        cases = load_dataset(args.dataset)
        if args.limit is not None:
            cases = cases[: args.limit]
        settings = get_llm_settings()
        output_path = args.output or (
            DEFAULT_OUTPUT_DIRECTORY
            / f"memory-extraction-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
        )
        print(
            f"Running {len(cases)} synthetic cases with "
            f"{settings.provider}/{settings.model}. "
            "Each case starts one model call; provider SDKs may retry transient failures."
        )
        extractor = create_memory_extractor()
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    try:
        results = run_evaluation(cases, extractor)
    finally:
        extractor.close()

    report = _write_report(
        results,
        provider=settings.provider,
        model=settings.model,
        output_path=output_path,
        requested_case_count=len(cases),
    )
    summary = report["summary"]
    assert isinstance(summary, dict)
    precision = summary["precision"]
    recall = summary["recall"]
    pass_rate = summary["pass_rate"]
    print(
        f"Cases: {summary['passed_cases']}/{summary['scored_case_count']} passed; "
        f"attempted={summary['attempted_case_count']}/{summary['case_count']}; "
        f"pass_rate={_format_metric(pass_rate)}; "
        f"precision={_format_metric(precision)}; recall={_format_metric(recall)}; "
        f"provider_errors={summary['execution_errors']}; "
        f"invalid_outputs={summary['invalid_model_outputs']}; "
        f"forbidden_hits={summary['forbidden_hits']}"
    )
    print(f"Report: {output_path}")
    return 0 if summary["run_status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
