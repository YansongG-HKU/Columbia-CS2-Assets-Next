"""Small offline regressions for hash-bound, non-overwriting reconstruction."""

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile, ZipInfo

from delivery import build, check_archive, checksum
from join_download import assemble, index as volume_index
from pack import check_paths, parse, sha, supplement_sources, ziprows
from replay import encode, decode, FORMAT, restore, safe, verify, validate, verify_zip


class DownloadTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        name = "CS2-Review-1.zip"
        source = self.root / "source"
        source.mkdir()
        self.file = source / name
        with ZipFile(self.file, "w") as z:
            z.writestr("Ready/a.fbx", bytes(range(128)))
        data = self.file.read_bytes()
        self.parts = volume_index(self.file, 67)
        self.digest = sha(data)
        for i in range(0, len(data), 67):
            (self.root / f"{name}.{1 + i // 67:03d}").write_bytes(data[i : i + 67])
        self.table = self.root / (name + ".parts.json")
        self.table.write_text(json.dumps(self.parts), encoding="utf8")
        self.dest = self.root / name

    def test_join_and_refuse_overwrite(self):
        self.assertEqual(assemble(self.table, self.digest), self.dest)
        self.assertEqual(self.file.read_bytes(), self.dest.read_bytes())
        self.assertRaises(ValueError, assemble, self.table, self.digest)

    def test_destination_appearing_while_joining_survives(self):
        from unittest.mock import patch

        get_size = Path.stat

        def add_destination(path, *args, **kwargs):
            if path.name == "partial.zip" and not self.dest.exists():
                self.dest.write_bytes(b"unrelated existing copy")
            return get_size(path, *args, **kwargs)

        with patch.object(Path, "stat", add_destination):
            self.assertRaises(FileExistsError, assemble, self.table, self.digest)
        self.assertEqual(self.dest.read_bytes(), b"unrelated existing copy")

    def test_absent_or_damaged_volume_leaves_no_output(self):
        p = self.root / (self.file.name + ".002")
        data = p.read_bytes()
        p.rename(self.root / "missing")
        self.assertRaises(ValueError, assemble, self.table, self.digest)
        p.write_bytes(bytes([data[0] ^ 1]) + data[1:])
        self.assertRaises(ValueError, assemble, self.table, self.digest)
        self.assertFalse(self.dest.exists())

    def test_index_needs_safe_name_and_independent_digest(self):
        self.assertRaises(ValueError, assemble, self.table, "a" * 64)
        self.parts["file"] = "../CS2-Review-1.zip"
        self.table.write_text(json.dumps(self.parts), encoding="utf8")
        self.assertRaises(ValueError, assemble, self.table, self.digest)
        self.assertFalse(self.dest.exists())


class PackageTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "sources"
        self.dest = self.root / "result"
        self.package = self.root / "checkpoint"
        self.package.mkdir()
        before = bytes(range(256)) * 90
        original = self.source / "separated" / "a" / "a.fbx"
        original.parent.mkdir(parents=True)
        original.write_bytes(before)
        dest = before[:601] + b"change" + before[607:]
        self.patch, uses = encode(before, dest)
        self.assertTrue(uses)
        self.assertEqual(decode(before, self.patch, len(dest), sha(dest)), dest)
        settings = b'{"sharedAssets":{}}'
        p2, uses = encode(b"", settings)
        self.assertFalse(uses)
        self.payloads = [self.patch, p2]
        base = dict(base="separated/a/a.fbx", base_sha256=sha(before))
        self.rows = {
            "a/a.fbx": dict(sha256=sha(dest), size=len(dest), patch=sha(self.patch), **base),
            "b/a.fbx": dict(sha256=sha(before), size=len(before), **base),
            "a/settings.json": dict(sha256=sha(settings), size=len(settings), patch=sha(p2)),
        }
        self.doc = dict(
            format=FORMAT,
            project="Next",
            revision="e" * 40,
            source_complete=True,
            editor="untested",
            release="not approved",
            files=self.rows,
            withheld={},
            parts={},
        )
        self.write()

    def write(self):
        stream = io.BytesIO()
        with ZipFile(stream, "w") as z:
            for data in self.payloads:
                z.writestr(ZipInfo(sha(data) + ".zst"), data)
        raw = stream.getvalue()
        for i, data in enumerate((raw[:57], raw[57:]), 1):
            name = f"changes.zip.part{i:03d}"
            (self.package / name).write_bytes(data)
            self.doc["parts"][name] = sha(data)
        (self.package / "index.json").write_text(json.dumps(self.doc), encoding="utf8")

    def run_restore(self):
        return restore(self.package, self.source, self.dest)

    def test_restore_both_modes_and_copy(self):
        self.assertEqual(self.run_restore(), 3)
        self.assertEqual(verify(self.doc, self.dest), 3)
        self.assertRaises(ValueError, self.run_restore)
        self.assertEqual(verify(self.doc, self.dest), 3)
        extra = self.dest / "stray"
        extra.write_bytes(b"x")
        self.assertRaises(ValueError, verify, self.doc, self.dest)

    def test_corrupted_source_is_not_published(self):
        (self.source / "separated/a/a.fbx").write_bytes(b"wrong version")
        self.assertRaisesRegex(ValueError, "Source drift", self.run_restore)
        self.assertFalse(self.dest.exists())
        self.assertFalse(list(self.root.glob(".cs2-*")))

    def test_damaged_part(self):
        (self.package / "changes.zip.part002").write_bytes(b"wrong part")
        self.assertRaisesRegex(ValueError, "chunk checksum", self.run_restore)
        self.assertFalse(self.dest.exists())

    def test_missing_or_extra_part(self):
        (self.package / "changes.zip.part003").write_bytes(b"extra")
        self.assertRaisesRegex(ValueError, "split set", self.run_restore)
        self.doc["parts"].pop("changes.zip.part001")
        self.assertRaisesRegex(ValueError, "parts", validate, self.doc)

    def test_orphaned_patch(self):
        self.payloads.append(b"extra")
        self.write()
        self.assertRaisesRegex(ValueError, "members", self.run_restore)
        self.assertFalse(self.dest.exists())

    def test_bad_member_and_oversized_frame(self):
        row = self.rows["a/a.fbx"]
        self.assertRaises(ValueError, decode, b"", self.patch, row["size"] + 5, row["sha256"])
        row["sha256"] = "a" * 64
        self.write()
        self.assertRaisesRegex(ValueError, "checksum", self.run_restore)
        self.assertFalse(self.dest.exists())

    def test_exclusion_cannot_leak(self):
        self.doc.update(source_complete=False, withheld={"item": {"files": {"a/a.fbx": "x"}}})
        self.assertRaises(ValueError, validate, self.doc)

    def test_no_source_overwrite(self):
        self.assertRaisesRegex(
            ValueError, "Separate input", restore, self.package, self.source, self.source / "new"
        )
        self.assertFalse((self.source / "new").exists())

    def test_case_insensitive_exclusion(self):
        self.doc.update(source_complete=False, withheld={"item": {"files": {"A/A.fbx": "x"}}})
        self.assertRaisesRegex(ValueError, "Excluded", validate, self.doc)
        self.rows.pop("a/a.fbx")
        self.assertRaises(ValueError, validate, self.doc)

    def bundle(self, **overrides):
        contents = {"Ready/Next/" + k: (self.dest / k).read_bytes() for k in self.rows}
        contents.update(overrides)
        path = self.root / "models.zip"
        with ZipFile(path, "w") as z:
            for name, data in contents.items():
                if data is not None:
                    z.writestr(name, data)
        return path

    def test_verify_project_archive_without_extraction(self):
        self.run_restore()
        path = self.bundle(**{"QA/summary.json": b"{}", "README.zh-CN.md": b"test"})
        self.assertEqual(verify_zip(self.doc, path), len(self.rows))
        for name, data in (
            ("Ready/Next/a/a.fbx", None),
            ("Ready/Next/a/a.fbx", b"old"),
            ("Ready/Next/z.fbx", b"extra"),
            ("Ready/Penn/z.fbx", b"wrong"),
            ("QA/model.fbx", b"not metadata"),
            ("QA/../readme.md", b"bad"),
        ):
            with self.subTest(name=name):
                self.assertRaises(ValueError, verify_zip, self.doc, self.bundle(**{name: data}))

    def prepare_delivery(self):
        self.run_restore()
        quality = self.root / "quality"
        quality.mkdir()
        self.package.rename(quality / "payload")
        at = quality / "payload/index.json"
        meta = dict(project="Next", revision=self.doc["revision"])
        src = dict(**meta, withheld={})
        stats = dict(
            **meta,
            withheld=[],
            files={".fbx": 2, ".json": 1},
            checked_fbx=2,
            editor="untested",
            release="not approved",
            index_sha256=sha(at.read_bytes()),
        )
        for name, obj in [("source-ledger", src), ("validation", stats)]:
            (quality / (name + ".json")).write_bytes(json.dumps(obj).encode())
        for name in ["README.md", "models.csv", "windows.csv", "surfaces.csv", "finishes.csv"]:
            (quality / name).write_bytes(b"heading\r\n")
        return quality, self.root / "project.zip"

    def test_archive_bound_to_evidence_and_no_overwrite(self):
        q, z = self.prepare_delivery()
        self.assertEqual(build(q, z, self.dest), 3)
        self.assertEqual(check_archive(q, z), 3)
        self.assertRaises(ValueError, build, q, z, self.dest)
        other = z.with_name("copy.zip")
        (q / "surfaces.csv").write_bytes(b"heading\n")
        build(q, other, self.dest)
        self.assertEqual(checksum(other), checksum(z))
        (q / "surfaces.csv").write_bytes(b"changed")
        self.assertRaises(ValueError, check_archive, q, z)

    def test_stale_index_and_machine_metadata_rejected(self):
        q, z = self.prepare_delivery()
        (q / "README.md").write_bytes(b"Z:" + b"/Users/example/documents")
        self.assertRaises(ValueError, build, q, z, self.dest)
        self.assertFalse(z.exists())
        (q / "README.md").write_bytes(b"readme")
        with (q / "payload/index.json").open("ab") as f:
            f.write(b" ")
        self.assertRaises(ValueError, build, q, z, self.dest)
        self.assertFalse(z.exists())

    def test_supplement_archive_or_directory(self):
        with TemporaryDirectory() as dest:
            root = Path(dest)
            archive = root / "campus.ZIP"
            with ZipFile(archive, "w") as z:
                z.writestr("batch05/prop.fbx", b"expected")
            direct = list(supplement_sources(archive))
            self.assertEqual(direct, list(supplement_sources(root)))
            self.assertEqual(direct[0][0], "supplement/campus.ZIP")
            self.assertEqual(list(ziprows(direct[0][1])), [("batch05/prop.fbx", b"expected")])
            with ZipFile(archive, "w") as z:
                z.writestr("../outside.fbx", b"bad")
            self.assertRaises(ValueError, list, ziprows(archive.read_bytes()))
            self.assertRaises(ValueError, list, supplement_sources(root / "missing.zip"))

    def test_duplicate_json_and_portability(self):
        self.assertRaises(ValueError, parse, b'{"file":1,"file":2}')
        self.assertRaises(ValueError, check_paths, ["X/a.fbx", "x/A.fbx"])
        for name in (
            "../bad.fbx",
            "a/../bad.png",
            "D:/a.fbx",
            "a//file.fbx",
            "a/PRN.fbx",
            "a/aux .fbx",
            "a/x. /a.png",
            "/abs.fbx",
            "x/evil.cmd",
            "foo.txt:ads.fbx",
            "x/file?.png",
            "a\\x.fbx",
        ):
            with self.subTest(name=name):
                self.assertRaises(ValueError, safe, name)


if __name__ == "__main__":
    unittest.main()
