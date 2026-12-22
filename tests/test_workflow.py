import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from steam_dino.artifacts import sha256_file
from steam_dino.config import DINO_REPOSITORY, DINO_REVISION, get_model_config
from steam_dino.search import normalize_rows
from steam_dino.workflow import (
    FeatureIndex,
    export_matches,
    extract_directory,
    find_unique_games,
    load_feature_index,
    similar_games,
)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.features = normalize_rows(
            np.asarray(
                [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]],
                dtype=np.float32,
            )
        )
        self.index = FeatureIndex(
            app_ids=("1", "2", "3"),
            features=self.features,
            metadata={
                "model": {"name": "SimpleS16"},
                "features_sha256": "test-digest",
            },
        )

    def tearDown(self):
        self.temporary.cleanup()

    def _write_loadable_index(self):
        config = get_model_config("SimpleS16")
        features = np.zeros((3, config.feature_dim), dtype=np.float32)
        features[:, 0] = 1.0
        path = self.root / "features.npy"
        with path.open("wb") as handle:
            np.save(handle, features, allow_pickle=False)
        metadata = {
            "format_version": 1,
            "model": config.to_dict(),
            "dino_repository": DINO_REPOSITORY,
            "dino_revision": DINO_REVISION,
            "app_ids": ["1", "2", "3"],
            "num_images": 3,
            "feature_dim": config.feature_dim,
            "features_file": path.name,
            "features_sha256": sha256_file(path),
            "checkpoint_sha256": None,
        }
        path.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
        return path

    def test_index_caches_normalized_features(self):
        index = FeatureIndex(
            app_ids=("1", "2"),
            features=np.asarray([[2.0, 0.0], [0.0, 4.0]], dtype=np.float32),
            metadata={},
        )
        np.testing.assert_array_equal(
            index.normalized_features,
            np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        )
        np.testing.assert_array_equal(index.features[0], [2.0, 0.0])

    def test_similar_games_excludes_query(self):
        results = similar_games(self.index, "1", k=1)
        self.assertEqual(results[0]["app_id"], "2")

    def test_unique_games_ranks_lowest_nearest_similarity_first(self):
        results = find_unique_games(self.index, limit=3)
        self.assertEqual(results[0]["app_id"], "3")
        self.assertEqual(results[0]["nearest_app_id"], "2")

    def test_export_contains_no_self_matches(self):
        paths = export_matches(self.index, self.root / "export", num_neighbors=1)
        matches = np.load(paths["matches"], allow_pickle=False)
        np.testing.assert_array_equal(matches[:, 0], [1, 0, 1])
        app_ids = json.loads(Path(paths["app_ids"]).read_text(encoding="utf-8"))
        self.assertEqual(app_ids, ["1", "2", "3"])
        metadata = json.loads(Path(paths["metadata"]).read_text(encoding="utf-8"))
        self.assertTrue(metadata["exclude_self"])
        self.assertEqual(metadata["matches_sha256"], sha256_file(paths["matches"]))

    def test_loadable_index_verifies_metadata_and_digest(self):
        path = self._write_loadable_index()
        loaded = load_feature_index(path, expected_model="SimpleS16")
        self.assertEqual(loaded.app_ids, ("1", "2", "3"))
        with self.assertRaisesRegex(ValueError, "Expected model"):
            load_feature_index(path, expected_model="ComplexS16")
        with path.open("ab") as handle:
            handle.write(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            load_feature_index(path)

    def test_non_numeric_image_filename_fails_before_model_loading(self):
        image_dir = self.root / "images"
        image_dir.mkdir()
        (image_dir / "not-an-app-id.jpg").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "numeric Steam app ID"):
            extract_directory(
                image_dir,
                self.root / "features.npy",
                get_model_config("SimpleS16"),
            )


if __name__ == "__main__":
    unittest.main()
