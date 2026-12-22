import time
import tracemalloc
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class EvaluationResult:
    k: int
    recall_at_k: float
    mrr: float
    evaluated_queries: int
    skipped_queries: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class BenchmarkResult:
    elapsed_seconds: float
    peak_python_memory_bytes: int

    def to_dict(self) -> dict:
        return asdict(self)


def _unique(values) -> list:
    return list(dict.fromkeys(values))


def recall_at_k(ranked_ids, relevant_ids, k: int = 10) -> float:
    if k < 1:
        raise ValueError("k must be positive")
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("At least one relevant item is required")
    ranked = _unique(ranked_ids)[:k]
    return len(relevant.intersection(ranked)) / len(relevant)


def reciprocal_rank(ranked_ids, relevant_ids) -> float:
    relevant = set(relevant_ids)
    for rank, item in enumerate(_unique(ranked_ids), start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def evaluate_rankings(
    rankings: dict,
    relevance: dict,
    k: int = 10,
    exclude_query: bool = True,
) -> EvaluationResult:
    if k < 1:
        raise ValueError("k must be positive")

    recalls = []
    reciprocal_ranks = []
    skipped = 0

    for query, relevant_values in relevance.items():
        if query not in rankings:
            skipped += 1
            continue
        relevant = set(relevant_values)
        ranked = list(rankings[query])
        if exclude_query:
            relevant.discard(query)
            ranked = [item for item in ranked if item != query]
        if not relevant:
            skipped += 1
            continue
        recalls.append(recall_at_k(ranked, relevant, k))
        reciprocal_ranks.append(reciprocal_rank(ranked, relevant))

    if not recalls:
        raise ValueError("No query has both a ranking and at least one relevant item")

    return EvaluationResult(
        k=k,
        recall_at_k=sum(recalls) / len(recalls),
        mrr=sum(reciprocal_ranks) / len(reciprocal_ranks),
        evaluated_queries=len(recalls),
        skipped_queries=skipped,
    )


def benchmark_call(function) -> tuple[object, BenchmarkResult]:
    tracemalloc.start()
    started = time.perf_counter()
    try:
        result = function()
    except Exception:
        tracemalloc.stop()
        raise
    elapsed = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, BenchmarkResult(
        elapsed_seconds=elapsed,
        peak_python_memory_bytes=peak,
    )


def format_comparison_markdown(rows: list[dict]) -> str:
    if not rows:
        raise ValueError("At least one comparison row is required")
    k_values = {row["k"] for row in rows}
    if len(k_values) != 1:
        raise ValueError("Comparison rows must use the same k")
    k = k_values.pop()
    lines = [
        f"| Model | Recall@{k} | MRR | Elapsed seconds | Peak Python memory bytes |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['recall_at_k']:.6f} | {row['mrr']:.6f} "
            f"| {row['elapsed_seconds']:.6f} | {row['peak_python_memory_bytes']} |"
        )
    return "\n".join(lines)
