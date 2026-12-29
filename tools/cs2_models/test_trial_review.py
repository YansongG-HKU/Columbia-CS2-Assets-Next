"""Only synthetic worksheets live here. No model receives an Editor outcome from this suite."""

import csv
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from editor_trials import HEAD, TESTS, UNTESTED
from pack import sha
from trial_review import NAME, inspect, prepare, template


def dump(*rows):
    s = StringIO(newline="")
    writer = csv.DictWriter(s, fieldnames=HEAD)
    writer.writeheader()
    writer.writerows(rows)
    return s.getvalue().encode("utf-8-sig")


def example(label):
    return dict(
        trial="Test/single/" + label,
        project="Test",
        asset=label,
        variant="single",
        location="Ready/Test/" + label,
        watch="synthetic fixture",
        output_index_sha256=sha(b"outputs"),
        context_file="Test/build.json",
        context_sha256=sha(b"build"),
        status=UNTESTED,
        **dict.fromkeys(TESTS, UNTESTED),
    )


class RecordChecks(unittest.TestCase):
    def setUp(self):
        case = TemporaryDirectory()
        self.addCleanup(case.cleanup)
        self.root = Path(case.name)
        self.first = example("Dummy")
        self.other = example("Fixture")
        self.empty = dump(self.first, self.other)
        self.done = dict(
            self.first,
            editor_build="test",
            preset="test",
            test_save="test",
            evidence="evidence.png",
            reviewer="unit",
            utc="2026-12-26T12:00:00Z",
            import_log="test.log",
            status="PASS",
        )
        self.done.update(dict.fromkeys(TESTS, "PASS"))

    def package(self, context=b"build"):
        p = self.root / "test.zip"
        with ZipFile(p, "w") as z:
            z.writestr(NAME, self.empty)
            z.writestr("Test/build.json", context)
            z.writestr("Test/output_sha256.json", b"outputs")
            for item in (self.first, self.other):
                z.writestr(item["location"] + "/settings.json", b"{}")
                z.writestr(item["location"] + "/" + item["asset"] + ".fbx", b"fixture")
        return p, sha(p.read_bytes())

    def test_template_pin_context_and_non_overwrite(self):
        source, pin = self.package()
        self.assertEqual(template(source, pin), self.empty)
        self.assertRaises(ValueError, template, source, "0" * 64)
        self.assertRaises(ValueError, template, *self.package(b"changed"))
        dest = self.root / "copy"
        prepare(self.empty, dest)
        self.assertRaises(ValueError, prepare, b"different", dest)
        self.assertEqual((dest / NAME).read_bytes(), self.empty)

    def test_incomplete_reordered_and_failed(self):
        row = dict(self.done, flat_day=UNTESTED, status=UNTESTED)
        counts, cells, files, manual = inspect(self.empty, dump(self.other, row))
        self.assertEqual(counts, {"PARTIAL": 1, UNTESTED: 1})
        self.assertEqual(cells, {"PASS": 7, UNTESTED: 9})
        self.assertFalse(files)
        for value in ["BLOCKED missing project", "N/A missing feature"]:
            row = dict(self.first, flat_day=value, status="BLOCKED")
            self.assertEqual(inspect(self.empty, dump(row, self.other))[0]["BLOCKED"], 1)
            row = dict(self.done, slope_day="FAIL", flat_day=value, status="FAIL")
            self.assertEqual(inspect(self.empty, dump(row, self.other))[0]["FAIL"], 1)

    def test_reject_identity_change_duplicate_omissions_and_false_status(self):
        for v in (
            dump(self.other),
            dump(self.other, self.other),
            dump(self.first, self.other, example("extra")),
            self.empty.replace(b",watch,", b",trial,"),
        ):
            self.assertRaises(ValueError, inspect, self.empty, v)
        for bad in (
            dict(watch=""),
            dict(output_index_sha256="0" * 64),
            dict(utc="2026-01-01T11:00:00"),
            dict(preset=""),
            dict(collision=UNTESTED),
            dict(flat_day="N/A"),
            dict(save_reload="FAIL"),
        ):
            self.assertRaises(ValueError, inspect, self.empty, dump(dict(self.done, **bad), self.other))

    def test_failures_placeholders_and_unrun_rows_need_consistent_records(self):
        for row in (
            dict(self.first, flat_day="BLOCKED", status="BLOCKED"),
            dict(self.first, collision="FAIL", status="FAIL"),
            dict(self.first, utc="invalid"),
            dict(self.first, evidence="../x"),
            dict(self.done, utc="2001-05-02T11:11:00Z"),
            dict(self.done, utc="9999-11-02T12:00:00Z"),
            dict(self.done, editor_build="not_run"),
            dict(self.done, test_save="TBD"),
            dict(self.done, reviewer="NOT_RUN"),
            dict(self.done, preset=" N/A "),
        ):
            self.assertRaises(ValueError, inspect, self.empty, dump(row, self.other))

    def test_reused_and_unrecognized_observations_need_manual_review(self):
        from base64 import b64decode

        image = b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        )
        (self.root / "test.log").write_bytes(b"fixture log")
        for name in ("evidence.png", "other.png"):
            (self.root / name).write_bytes(image)
        second = dict(
            self.done,
            trial=self.other["trial"],
            asset="Fixture",
            location=self.other["location"],
            evidence="other.png",
        )
        raw = dump(self.done, second)
        self.assertEqual(len(inspect(self.empty, raw, self.root)[3]), 2)
        self.assertFalse(inspect(self.empty, dump(self.done, self.other), self.root)[3])
        (self.root / "other.png").write_bytes(b"unrelated script")
        self.assertEqual(inspect(self.empty, raw, self.root)[3], [second["trial"]])

    def test_local_files_only_and_untested_never_pass(self):
        self.assertEqual(inspect(self.empty, self.empty, self.root)[0], {UNTESTED: 2})
        raw = dump(self.done, self.other)
        self.assertRaises(OSError, inspect, self.empty, raw, self.root)
        (self.root / "evidence.png").write_bytes(b"test fixture")
        (self.root / "test.log").write_bytes(b"")
        self.assertRaises(ValueError, inspect, self.empty, raw, self.root)
        (self.root / "test.log").write_bytes(b"different fixture")
        counts, cells, files, manual = inspect(self.empty, raw, self.root)
        self.assertEqual(len(files), 2)
        self.assertEqual(counts, {"PASS": 1, UNTESTED: 1})
        self.assertEqual(cells, {"PASS": 8, UNTESTED: 8})
        for name in ("../test.log", "test.log", "/outside.log"):
            self.assertRaises(
                ValueError, inspect, self.empty, dump(dict(self.done, evidence=name), self.other), self.root
            )


if __name__ == "__main__":
    unittest.main()
