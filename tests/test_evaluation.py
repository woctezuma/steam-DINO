import unittest

from steam_dino.evaluation import (
    benchmark_call,
    evaluate_rankings,
    recall_at_k,
    reciprocal_rank,
)


class EvaluationTests(unittest.TestCase):
    def test_recall_and_reciprocal_rank(self):
        ranked = ["x", "a", "a", "b"]
        relevant = {"a", "b"}
        self.assertEqual(recall_at_k(ranked, relevant, k=2), 0.5)
        self.assertEqual(recall_at_k(ranked, relevant, k=3), 1.0)
        self.assertEqual(reciprocal_rank(ranked, relevant), 0.5)
        self.assertEqual(reciprocal_rank(["x"], relevant), 0.0)

    def test_aggregate_metrics_and_skipped_queries(self):
        result = evaluate_rankings(
            rankings={"q": ["x", "a", "b"], "empty": ["x"]},
            relevance={"q": ["q", "a", "b"], "empty": [], "missing": ["a"]},
            k=2,
        )
        self.assertEqual(result.recall_at_k, 0.5)
        self.assertEqual(result.mrr, 0.5)
        self.assertEqual(result.evaluated_queries, 1)
        self.assertEqual(result.skipped_queries, 2)

    def test_query_and_duplicate_rankings_are_excluded(self):
        result = evaluate_rankings(
            rankings={"q": ["q", "q", "a"]},
            relevance={"q": ["q", "a"]},
            k=1,
        )
        self.assertEqual(result.recall_at_k, 1.0)
        self.assertEqual(result.mrr, 1.0)

    def test_no_evaluable_query_raises(self):
        with self.assertRaisesRegex(ValueError, "No query"):
            evaluate_rankings({}, {"q": ["a"]})

    def test_benchmark_returns_result_and_measurements(self):
        result, benchmark = benchmark_call(lambda: {"ok": True})
        self.assertEqual(result, {"ok": True})
        self.assertGreaterEqual(benchmark.elapsed_seconds, 0)
        self.assertGreaterEqual(benchmark.peak_python_memory_bytes, 0)


if __name__ == "__main__":
    unittest.main()
