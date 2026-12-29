"""Test the offline archive without requiring any models or GUI."""

from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile
from review_bundle import PROJECTS, readback, seal, digest_table, read_page, local
from pack import sha


class ReviewBundleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.path = self.folder / "new.zip"
        self.items = {"index.html": (b"test", sha(b"test")), "Ready/Project/foo.fbx": (b"model", None)}
        self.revisions = {key: "a" * 40 for key in PROJECTS}

    def test_roundtrip_deterministic(self):
        rows = seal(self.path, self.items, self.revisions)
        other = self.folder / "another.zip"
        seal(other, dict(reversed(list(self.items.items()))), self.revisions)
        self.assertEqual(self.path.read_bytes(), other.read_bytes())
        self.assertEqual(readback(other, rows), 2)
        with self.assertRaises(FileExistsError):
            seal(other, self.items, self.revisions)

    def test_incomplete_or_unlisted(self):
        rows = seal(self.path, self.items, self.revisions)
        with self.assertRaises(ValueError):
            readback(self.path, {"false": [2, "0" * 64]})
        with ZipFile(self.path, "a") as z:
            z.writestr("notes.txt", "unexpected")
        with self.assertRaises(ValueError):
            readback(self.path, rows)

    def test_reject_stale_and_duplicate(self):
        with self.assertRaises(ValueError):
            seal(self.path, {"page": (b"changed", "0" * 64)}, self.revisions)
        with self.assertRaises(ValueError):
            seal(self.folder / "two.zip", {**self.items, "INDEX.HTML": (b"x", None)}, self.revisions)

    def test_wrong_metadata(self):
        for data in (
            {"a": [-1, "0" * 64]},
            {"../a": [1, "a" * 64]},
            {"a": [1, "abc"]},
            {"a": [True, "0" * 64]},
        ):
            with self.assertRaises(ValueError):
                digest_table(data)
        with self.assertRaises(ValueError):
            local(self.folder, "../extra")
        with self.assertRaises(ValueError):
            read_page(b"<h1>Demo</h1>")


if __name__ == "__main__":
    unittest.main()
