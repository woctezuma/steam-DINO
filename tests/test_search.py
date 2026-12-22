import unittest

import numpy as np

from steam_dino.search import cosine_topk, normalize_rows


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.features = normalize_rows(
            np.asarray(
                [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]],
                dtype=np.float32,
            )
        )

    def test_self_exclusion_and_batching(self):
        scores, indices = cosine_topk(
            self.features,
            self.features,
            k=1,
            exclude_self=True,
            batch_size=2,
        )
        np.testing.assert_array_equal(indices[:, 0], [1, 0, 1])
        self.assertTrue(np.all(scores[:, 0] <= 1.0))

    def test_query_search_orders_by_similarity(self):
        scores, indices = cosine_topk(
            self.features[:1],
            self.features,
            k=2,
        )
        np.testing.assert_array_equal(indices[0], [0, 1])
        self.assertGreater(scores[0, 0], scores[0, 1])

    def test_zero_norm_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "non-zero"):
            normalize_rows([[0.0, 0.0]])

    def test_invalid_dimensions_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "dimensions must match"):
            cosine_topk([[1.0, 0.0]], [[1.0, 0.0, 0.0]], k=1)

    def test_non_finite_values_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "non-finite"):
            cosine_topk([[np.nan, 0.0]], [[1.0, 0.0]], k=1)


if __name__ == "__main__":
    unittest.main()
