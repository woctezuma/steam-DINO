import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from steam_dino.artifacts import sha256_file
from steam_dino.cli import main
from steam_dino.config import DINO_REVISION, get_model_config
from steam_dino.search import normalize_rows


class CliTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def _write_index(self, filename, model_name):
        config = get_model_config(model_name)
        features = np.zeros((3, config.feature_dim), dtype=np.float32)
        features[:, :2] = [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]]
        features = normalize_rows(features)
        path = self.root / filename
        with path.open("wb") as handle:
            np.save(handle, features, allow_pickle=False)
        metadata = {
            "format_version": 1,
            "model": config.to_dict(),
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

    def test_compare_loads_indexes_and_prints_markdown(self):
        simple = self._write_index("simple.npy", "SimpleS16")
        complex_ = self._write_index("complex.npy", "ComplexS16")
        relevance = self.root / "relevance.json"
        relevance.write_text(
            json.dumps({"1": ["2"], "2": ["1"], "3": ["2"]}),
            encoding="utf-8",
        )
        output = io.StringIO()
        with redirect_stdout(output):
            main(
                [
                    "compare",
                    "--features",
                    str(simple),
                    str(complex_),
                    "--relevance",
                    str(relevance),
                    "--k",
                    "1",
                    "--ranking-depth",
                    "2",
                    "--query-count",
                    "2",
                    "--batch-size",
                    "2",
                ]
            )
        table = output.getvalue()
        self.assertIn("| Model | Recall@1 | MRR |", table)
        self.assertIn("| SimpleS16 | 1.000000 | 1.000000 |", table)
        self.assertIn("| ComplexS16 | 1.000000 | 1.000000 |", table)


if __name__ == "__main__":
    unittest.main()
