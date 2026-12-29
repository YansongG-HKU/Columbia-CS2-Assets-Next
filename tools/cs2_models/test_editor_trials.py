"""Unrun stays unrun. Replacements, repeated names and site trials need distinct identities."""

from copy import deepcopy
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from editor_trials import TESTS, UNTESTED, checklist, verify
from model_report import csv_file


def item(p, kind="building"):
    return dict(id=p + "/A", p=p, asset="A", dir="a", kind=kind, special=[], notes=[], alerts=[], windows=[])


class TrialTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.models = [item("Next"), item("Chicago"), item("Skybridge", "bridge")]
        self.groups = {
            "Court": dict(project="Chicago", members={"A": {}}, joint={"bodies": 1}, compatible=True),
            "Crossing": dict(project="Skybridge", members={"A": [{}]}),
        }
        self.sites = {"Next/A": {"plan": {}}}
        for p in ("Next", "Chicago", "Skybridge"):
            d = self.path / p
            d.mkdir()
            for file in ("output_sha256", "build", "assemblies", "assembly-joins"):
                (d / (file + ".json")).write_bytes(b"{}")
        (self.path / "site-plans.json").write_bytes(b"{}")
        self.args = (self.path, self.models, self.groups, self.sites)

    def test_blank_handoff_and_scope(self):
        rows = checklist(*self.args)
        self.assertEqual(len(rows), 8)
        table = self.path / "trials.csv"
        csv_file(table, rows)
        with table.open("r", encoding="utf-8-sig", newline="") as fp:
            restored = list(csv.DictReader(fp))
        verify(restored, *self.args)
        self.assertEqual(len({r["trial"] for r in restored}), 7)
        self.assertEqual({r["variant"] for r in restored}, {"single", "site", "assembled", "joined"})
        for r in restored:
            self.assertTrue(all(r[k] == UNTESTED for k in [*TESTS, "status"]))
        with self.assertRaises(ValueError):
            verify(restored[:-1], *self.args)
        for column in ("status", "lod_in", "watch", "asset", "output_index_sha256"):
            corrupt = deepcopy(restored)
            corrupt[0][column] = "PASS"
            with self.assertRaises(ValueError):
                verify(corrupt, *self.args)
        (self.path / "Chicago" / "assembly-joins.json").write_bytes(b'{"changed":true}')
        with self.assertRaises(ValueError):
            verify(restored, *self.args)

    def test_emissive_props_have_a_separate_light_trial(self):
        self.models[0]["kind"] = "prop"
        light = {"local": [0, 2, 0]}
        self.sites["Next/A"] = {"lights": [light, light]}
        head, *body = checklist(*self.args)
        rows = [dict(zip(head, r, strict=True)) for r in body if r[1] == "Next"]
        self.assertEqual([r["variant"] for r in rows], ["single", "lights"])
        self.assertEqual(rows[1]["location"], "light-anchors.csv")
        self.assertIn("2 个独立光源", rows[1]["watch"])
        self.assertEqual(rows[1]["status"], UNTESTED)
        for kind, site in (
            ("prop", {"lights": []}),
            ("prop", {"lights": [{}]}),
            ("prop", {"lights": [light], "plan": {}}),
            ("bridge", {"lights": [light]}),
            ("building", {"lights": [light]}),
            ("prop", {"plan": {}}),
        ):
            with self.subTest(kind=kind, site=site), self.assertRaises(ValueError):
                self.models[0]["kind"] = kind
                self.sites["Next/A"] = site
                checklist(*self.args)

    def test_unbound_groups_and_sites_are_rejected(self):
        self.sites["Unknown/A"] = {}
        with self.assertRaises(ValueError):
            checklist(*self.args)
        del self.sites["Unknown/A"]
        self.groups["Court"]["members"]["New"] = {}
        with self.assertRaises(ValueError):
            checklist(*self.args)


if __name__ == "__main__":
    unittest.main()
