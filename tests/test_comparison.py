import unittest

import numpy as np

from steam_dino.evaluation import format_comparison_markdown
from steam_dino.search import normalize_rows
from steam_dino.workflow import FeatureIndex, compare_indexes


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.features = normalize_rows(
            np.asarray(
                [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]],
                dtype=np.float32,
            )
        )
        self.relevance = {
            "1": ["2"],
            "2": ["1"],
            "3": ["2"],
        }

    def _index(self, model):
        return FeatureIndex(
            app_ids=("1", "2", "3"),
            features=self.features,
            metadata={
                "model": {"name": model},
                "features_sha256": "test-digest",
            },
        )

    def test_compare_generates_rankings_for_each_index(self):
        rows = compare_indexes(
            [self._index("SimpleS16"), self._index("ComplexS16")],
            self.relevance,
            k=1,
            ranking_depth=2,
            query_count=2,
            batch_size=2,
        )
        self.assertEqual([row["model"] for row in rows], ["SimpleS16", "ComplexS16"])
        for row in rows:
            self.assertEqual(row["recall_at_k"], 1.0)
            self.assertEqual(row["mrr"], 1.0)
            self.assertEqual(row["evaluated_queries"], 3)
            self.assertEqual(row["ranking_depth"], 2)

    def test_markdown_table_contains_requested_metrics(self):
        rows = compare_indexes(
            [self._index("SimpleS16")],
            self.relevance,
            k=1,
            ranking_depth=2,
            query_count=2,
        )
        table = format_comparison_markdown(rows)
        self.assertIn("| Model | Recall@1 | MRR | Elapsed seconds |", table)
        self.assertIn("| SimpleS16 | 1.000000 | 1.000000 |", table)

    def test_ranking_depth_must_cover_recall_cutoff(self):
        with self.assertRaisesRegex(ValueError, "ranking_depth"):
            compare_indexes(
                [self._index("SimpleS16")],
                self.relevance,
                k=2,
                ranking_depth=1,
            )


if __name__ == "__main__":
    unittest.main()
