"""Evaluate embedding-based search with a synthetic query/memory dataset."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from agentic_memory.memory.embeddings import close_embedding_provider, get_embedding_provider
from evals.retrieval import RetrievalCase, score_case, summarize

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "evals/datasets/memory_retrieval_v1.jsonl"
DEFAULT_OUTPUT = ROOT / ".local/evaluations"


def load_dataset(path: Path) -> list[RetrievalCase]:
    cases: list[RetrievalCase] = []
    seen: set[str] = set()
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            case = RetrievalCase.model_validate_json(line)
        except ValueError as exc:
            raise ValueError(f"Invalid retrieval evaluation case on line {line_number}") from exc
        if case.id in seen:
            raise ValueError(f"Duplicate retrieval evaluation case ID: {case.id}")
        seen.add(case.id)
        cases.append(case)
    if not cases:
        raise ValueError(f"Retrieval evaluation dataset is empty: {path}")
    return cases


def run(cases: list[RetrievalCase]) -> dict[str, object]:
    provider = get_embedding_provider()
    try:
        all_documents = [text for case in cases for text in case.memories.values()]
        all_vectors = iter(provider.embed_documents(all_documents))
        results: list[dict[str, object]] = []
        for case in cases:
            memory_vectors = {
                memory_id: next(all_vectors) for memory_id in case.memories
            }
            query_vector = provider.embed_query(case.query)
            results.append(score_case(case, query_vector, memory_vectors))
        return {
            "provider": "google",
            "model": provider.model,
            "dimensions": provider.dimensions,
            "metrics": summarize(results),
            "cases": results,
        }
    finally:
        close_embedding_provider()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-model-calls", action="store_true")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if not args.confirm_model_calls:
        parser.error("pass --confirm-model-calls to send synthetic text to Google")
    try:
        cases = load_dataset(args.dataset)
        report = run(cases)
    except Exception as exc:
        print(f"Retrieval evaluation stopped ({type(exc).__name__}).", file=sys.stderr)
        return 1

    args.output_directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_path = args.output_directory / f"memory-retrieval-{timestamp}.json"
    report["created_at"] = datetime.now(timezone.utc).isoformat()
    report["dataset"] = args.dataset.name
    output_path.write_text(json.dumps(report, indent=2) + "\n")
    metrics = report["metrics"]
    assert isinstance(metrics, dict)
    print(
        f"Cases: {metrics['case_count']}; hit@3={metrics['hit_rate_at_k']:.3f}; "
        f"MRR={metrics['mean_reciprocal_rank']:.3f}; "
        f"precision@3={metrics['mean_precision_at_k']:.3f}"
    )
    print(f"Report: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
