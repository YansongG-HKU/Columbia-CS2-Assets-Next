"""Offline client tests exercise the same GET path as the release download."""

import hashlib
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout

from fetch_download import PACKAGES, RELEASE, receive


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Draft:
    def __init__(self, single=False):
        self.chunks = [b"near", b"half", b"far"] if not single else [b"candidate"]
        self.full = b"".join(self.chunks)
        self.h = digest(self.full)
        self.project = "Next" if single else "Dashboard"
        repo, self.name = PACKAGES[self.project]
        self.api = "repos/YansongG-HKU/" + repo + "/releases"
        self.rows = [{"name": "previous-" + str(i)} for i in range(99)]
        self.assets = {}
        self.received = []

        def put(name, data):
            number = len(self.assets) + 1
            self.assets[number] = data
            self.rows.append(
                dict(id=number, name=name, size=len(data), state="uploaded", digest="sha256:" + digest(data))
            )

        if not single:
            table = dict(
                format="cs2-zip-parts-1",
                file=self.name,
                size=len(self.full),
                sha256=self.h,
                parts=[dict(size=len(s), sha256=digest(s)) for s in self.chunks],
            )
            put(self.name + ".parts.json", json.dumps(table).encode())
        for i, part in enumerate(self.chunks, 1):
            put(self.name + ("" if single else f".{i:03}"), part)

    def get(self, path, binary=False):
        if binary:
            key = int(path.rsplit("/", 1)[-1])
            assert path == self.api + "/assets/" + str(key)
            self.received.append(key)
            return self.assets[key]
        if path == self.api + "?per_page=100&page=1":
            return [dict(tag_name=RELEASE, id=13)]
        if path == self.api + "/13/assets?per_page=100&page=1":
            return self.rows[:100]
        if path == self.api + "/13/assets?per_page=100&page=2":
            return self.rows[100:]
        raise AssertionError("Unexpected endpoint")


class DownloadTests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.dest = Path(t.name)
        self.d = Draft()

    def pending(self):
        return self.dest / (self.d.name + "." + self.d.h + ".partial")

    def execute(self, expected=None):
        with redirect_stdout(StringIO()):
            return receive(self.d.project, expected or self.d.h, self.dest, self.d.get)

    def test_single_blob_digest_and_no_overwrite(self):
        self.d = Draft(True)
        with self.assertRaises(ValueError):
            self.execute("e" * 64)
        self.assertEqual(self.d.received, [])
        p = self.execute()
        self.assertEqual(p.read_bytes(), self.d.full)
        self.assertEqual(p, self.execute())
        self.assertEqual([1], self.d.received)
        p.write_bytes(b"mine")
        with self.assertRaises(ValueError):
            self.execute()
        self.assertEqual(p.read_bytes(), b"mine")

    def test_page_two_resume_at_every_byte(self):
        for k in range(len(self.d.full) + 1):
            with self.subTest(k=k):
                self.d.received.clear()
                partial = self.pending()
                partial.write_bytes(self.d.full[:k])
                out = self.execute()
                self.assertFalse(partial.exists())
                self.assertEqual(out.read_bytes(), self.d.full)
                self.assertEqual(self.d.received, [1] + [n for n, b in [(2, 4), (3, 8), (4, 11)] if k < b])
                out.unlink()

    def test_interrupted_then_verified(self):
        data = self.d.assets[3]
        self.d.assets[3] = b"fail"
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.execute()
        self.assertEqual(self.pending().read_bytes(), b"near")
        self.d.assets[3] = data
        self.assertEqual(self.execute().read_bytes(), self.d.full)
        self.assertEqual(self.d.received, [1, 2, 3, 1, 3, 4])

    def test_invalid_inventory(self):
        for defect in ("missing", "duplicate", "renamed", "transit", "size", "tampered", "sha", "whole"):
            with self.subTest(defect=defect):
                self.d = Draft()
                rows = self.d.rows
                if defect == "missing":
                    rows.pop()
                if defect == "duplicate":
                    rows.append(rows[-1])
                if defect == "renamed":
                    rows[-1]["name"] = "../../different"
                if defect == "transit":
                    rows[-1]["state"] = "open"
                if defect == "size":
                    rows[-1]["size"] = 30
                if defect == "tampered":
                    self.d.assets[1] += b"x"
                if defect == "sha":
                    rows[-1]["digest"] = "sha256:" + "9" * 64
                if defect == "whole":
                    table = json.loads(self.d.assets[1])
                    self.d.h = table["sha256"] = "a" * 64
                    self.d.assets[1] = json.dumps(table).encode()
                    rows[99]["digest"] = "sha256:" + digest(self.d.assets[1])
                with self.assertRaises(ValueError):
                    self.execute()
                self.assertFalse((self.dest / self.d.name).exists())
                if defect != "whole":
                    self.assertFalse(self.pending().exists())

    def test_bad_prefix_and_link_are_preserved(self):
        path = self.pending()
        for raw in (b"X", b"nearhey", b"altered!", self.d.full + b"x"):
            path.write_bytes(raw)
            with self.assertRaises(ValueError):
                self.execute()
            self.assertEqual(path.read_bytes(), raw)
        path.write_bytes(b"near")
        other = self.dest / "other.bin"
        other.hardlink_to(path)
        with self.assertRaises(ValueError):
            self.execute()
        self.assertEqual(other.read_bytes(), b"near")

    def test_reject_invalid_digest_without_access(self):
        with self.assertRaises(ValueError):
            self.execute("xyz")
        self.assertEqual(self.d.received, [])
