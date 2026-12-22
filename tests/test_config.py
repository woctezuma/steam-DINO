import unittest

from steam_dino.config import DINO_REVISION, MODEL_CONFIGS, get_model_config


class ConfigTests(unittest.TestCase):
    def test_all_original_configurations_and_dimensions(self):
        expected = {
            "SimpleS16": 384,
            "ComplexS16": 1536,
            "SimpleS8": 384,
            "ComplexS8": 1536,
            "SimpleB16": 768,
            "ComplexB16": 1536,
            "SimpleB8": 768,
            "ComplexB8": 1536,
        }
        self.assertEqual(set(MODEL_CONFIGS), set(expected))
        for name, feature_dim in expected.items():
            with self.subTest(name=name):
                config = get_model_config(name)
                self.assertEqual(config.feature_dim, feature_dim)
                self.assertEqual(config.to_dict()["feature_dim"], feature_dim)
                self.assertTrue(config.checkpoint_url.endswith(config.checkpoint_path))

    def test_original_block_and_pooling_rules(self):
        small = get_model_config("ComplexS16")
        base = get_model_config("ComplexB16")
        self.assertEqual(small.n_last_blocks, 4)
        self.assertFalse(small.avgpool_patchtokens)
        self.assertEqual(base.n_last_blocks, 1)
        self.assertTrue(base.avgpool_patchtokens)

    def test_revision_is_pinned(self):
        self.assertRegex(DINO_REVISION, r"^[0-9a-f]{40}$")

    def test_unknown_model_has_actionable_error(self):
        with self.assertRaisesRegex(ValueError, "Available models"):
            get_model_config("unknown")


if __name__ == "__main__":
    unittest.main()
