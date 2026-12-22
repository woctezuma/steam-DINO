import unittest

import numpy as np

from steam_dino.smoke import run_smoke_test


class FakeExtractor:
    def __init__(self, features):
        self.features = np.asarray(features, dtype=np.float32)

    def extract_batch(self, images):
        return self.features[:len(images)]


class SmokeTests(unittest.TestCase):
    def setUp(self):
        self.features = np.asarray(
            [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.0, 1.0, 0.0]],
            dtype=np.float32,
        )
        self.features /= np.linalg.norm(self.features, axis=1, keepdims=True)

    def test_feature_shape_normalization_and_neighbors(self):
        result = run_smoke_test(
            ["a", "b", "c"],
            FakeExtractor(self.features),
            expected_dim=3,
        )
        self.assertEqual(result["feature_shape"], [3, 3])
        self.assertEqual(
            [row[0] for row in result["nearest_neighbor_indices"]],
            [1, 0, 1],
        )

    def test_wrong_feature_shape_fails(self):
        with self.assertRaisesRegex(AssertionError, "Expected feature shape"):
            run_smoke_test(
                ["a", "b"],
                FakeExtractor(self.features),
                expected_dim=4,
            )

    def test_unnormalized_features_fail(self):
        with self.assertRaisesRegex(AssertionError, "not L2-normalized"):
            run_smoke_test(
                ["a", "b"],
                FakeExtractor([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]),
                expected_dim=3,
            )


if __name__ == "__main__":
    unittest.main()
