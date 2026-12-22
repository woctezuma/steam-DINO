import tempfile
import unittest
from pathlib import Path

from steam_dino.artifacts import (
    download_verified,
    parse_manifest,
    sha256_file,
    verify_manifest,
    write_manifest,
)


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.file = self.root / "artifact.bin"
        self.file.write_bytes(b"abc")
        self.digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"

    def tearDown(self):
        self.temporary.cleanup()

    def test_sha256_and_manifest_round_trip(self):
        self.assertEqual(sha256_file(self.file), self.digest)
        manifest = write_manifest(
            [self.file],
            self.root / "checksums.sha256",
            root=self.root,
        )
        verified = verify_manifest(manifest, root=self.root)
        self.assertEqual(verified, {"artifact.bin": self.digest})

    def test_manifest_rejects_parent_paths(self):
        with self.assertRaisesRegex(ValueError, "inside the root"):
            parse_manifest(f"{self.digest}  ../artifact.bin")

    def test_manifest_normalizes_uppercase_digests(self):
        entries = parse_manifest(f"{self.digest.upper()}  artifact.bin")
        self.assertEqual(entries, [(self.digest, "artifact.bin")])

    def test_manifest_detects_modification(self):
        manifest = write_manifest(
            [self.file],
            self.root / "checksums.sha256",
            root=self.root,
        )
        self.file.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            verify_manifest(manifest, root=self.root)

    def test_existing_verified_download_is_reused(self):
        result = download_verified(
            "https://example.invalid/artifact.bin",
            self.file,
            self.digest,
            expected_size=3,
        )
        self.assertEqual(result, self.file)

    def test_existing_mismatched_download_is_preserved(self):
        with self.assertRaisesRegex(ValueError, "Existing file"):
            download_verified(
                "https://example.invalid/artifact.bin",
                self.file,
                "0" * 64,
            )
        self.assertEqual(self.file.read_bytes(), b"abc")


if __name__ == "__main__":
    unittest.main()
