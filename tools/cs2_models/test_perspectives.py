"""Small counterexamples for later camera passes and placement evidence."""

from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np

from assembly_contacts import inspect
from pack import sha
from perspective_audit import expected, verify_measurement, verify_group_entries
from surface_edits import digest, extended
from test_surfaces import sheet


class PerspectiveTests(unittest.TestCase):
    def test_chain_preserves_old_plans_and_catches_splices(self):
        base = {"One": dict(stem="One", before="a", after="b")}
        extras = dict(
            format="cs2-perspectives-1",
            baseline=digest(base),
            models={
                "One": [dict(stem="One", before="b", after="c"), dict(stem="One", before="c", after="d")],
                "Two": [dict(stem="Two", before="e", after="f")],
            },
        )
        new = extended(base, extras)
        self.assertEqual(new["One"]["primary"], base["One"])
        self.assertEqual(new["One"]["before"], "a")
        self.assertEqual(new["One"]["baseline"], "b")
        self.assertEqual(new["One"]["after"], "d")
        self.assertIsNone(new["Two"]["primary"])
        self.assertEqual(base["One"]["after"], "b")
        for bad in (
            dict(stem="Other"),
            dict(before="x"),
            dict(after="c"),
            dict(precision=[]),
            dict(hidden_fragments=[]),
        ):
            broken = deepcopy(extras)
            broken["models"]["One"][1].update(bad)
            self.assertRaises(ValueError, extended, base, broken)
        self.assertRaises(ValueError, extended, {}, extras)
        self.assertRaises(ValueError, extended, base, dict(extras, models={}))

    def setUp(self):
        self.grid = expected(False)
        self.info = dict(meshes={"Model": dict(output_sha256="after")})
        self.plan = dict(precision=[{}], baseline="start")
        frames = [
            dict(resolution=res, cameras=n, coplanar_pairs=1, conflict_pixels=0, occupied_pixels=100)
            for res, n in self.grid[-2:]
        ]
        data = dict(contacts=1, frames=frames)
        comp = [
            dict(
                resolution=r,
                cameras=n,
                lost=0,
                added=0,
                pixels_over_threshold=0,
                min_iou=1,
                depth_threshold_m=0.001,
                max_depth_delta_m=0.00005,
                reference_pixels=4,
            )
            for r, n in self.grid
        ]
        self.rec = dict(
            verified="after", baseline="start", before=deepcopy(data), after=data, support={}, comparison=comp
        )

    def test_no_change_needs_complete_clean_evidence(self):
        clean = dict(baseline="after", verified="after", before=self.rec["before"], after=self.rec["after"])
        fields = verify_measurement("Model", self.info, {}, clean, self.grid, (0, 0, 0), self.grid)
        self.assertEqual(fields[3], 168)
        clean["before"]["frames"].pop()
        self.assertRaises(
            ValueError, verify_measurement, "Model", self.info, {}, clean, self.grid, (0, 0, 0), self.grid
        )

    def test_standalone_prop_in_bridge_uses_both_grids(self):
        clean = dict(baseline="after", verified="after", before=self.rec["before"], after=self.rec["after"])
        fields = verify_measurement("Model", self.info, {}, clean, self.grid, (6, 0, 0), expected(True))
        self.assertEqual([fields[3], fields[6], fields[7]], [168, 6, 298])
        self.assertRaises(
            ValueError,
            verify_measurement,
            "Model",
            self.info,
            {},
            clean,
            expected(True),
            (6, 0, 0),
            expected(True),
        )

    def test_assembly_only_hit_can_justify_repair(self):
        def run(counts):
            return verify_measurement("Model", self.info, self.plan, self.rec, self.grid, counts, self.grid)

        self.assertEqual(run((1, 2, 0))[8:11], [2, 0, 225])
        self.assertRaises(ValueError, run, (1, 0, 0))
        self.assertRaises(ValueError, run, (1, 3, 1))
        self.rec["before"]["frames"][-1]["conflict_pixels"] = 3
        self.assertEqual(run((0, 0, 0))[4], 3)
        self.rec["after"]["frames"][-1]["conflict_pixels"] = 1
        self.assertRaises(ValueError, run, (0, 0, 0))

    def test_depth_coverage_and_support(self):
        for diff in (
            dict(lost=1),
            dict(added=1),
            dict(pixels_over_threshold=1),
            dict(max_depth_delta_m=0.001001),
            dict(cameras=0),
            dict(resolution=1),
            dict(depth_threshold_m=0.01),
        ):
            rec = deepcopy(self.rec)
            rec["comparison"][-1].update(diff)
            self.assertRaises(
                ValueError,
                verify_measurement,
                "Model",
                self.info,
                self.plan,
                rec,
                self.grid,
                (1, 1, 0),
                self.grid,
            )
        for diff in (
            dict(verified="x"),
            dict(baseline="x"),
            dict(comparison=[]),
            dict(support=dict(before=dict(hits=4), after=dict(hits=3))),
        ):
            self.assertRaises(
                ValueError,
                verify_measurement,
                "Model",
                self.info,
                self.plan,
                dict(self.rec, **diff),
                self.grid,
                (1, 1, 0),
                self.grid,
            )

    def test_window_sampling_requires_all_native_faces(self):
        from support import DENSE
        from finish_audit import check_support

        self.info["meshes"]["Model_Win"] = {"after": {"triangles": 2}}
        self.assertRaises(ValueError, check_support, "Model", self.info, {})
        n = 2 * len(DENSE)
        row = dict(probes=n, hits=n - 1, backfaces=1)
        self.assertEqual(check_support("Model", self.info, dict(before=row, after=row)), n)
        for diff in (dict(probes=1), dict(hits=n), dict(backfaces=0)):
            self.assertRaises(
                ValueError, check_support, "Model", self.info, dict(before=row, after=dict(row, **diff))
            )

    def test_bridge_body_uses_its_asset_as_the_default_id(self):
        from perspective_audit import placements

        group = {"instances": [dict(asset="Base"), dict(asset="Lamp", id="Lamp03")]}
        self.assertEqual([t[:2] for t in placements(group)], [("Base", "Base"), ("Lamp03", "Lamp")])

    def test_instance_and_level_evidence(self):
        group = {"instances": [{"asset": "Lamp", "id": "L1"}, {"asset": "Lamp", "id": "L2"}]}
        raw = json.dumps({"groups": {str(i): group for i in range(11)}}).encode()

        def tier(level):
            return dict(members={"L1": "Lamp" + level, "L2": "Lamp" + level}, before={"L1": 2}, after={})

        study = {
            str(i): {level or "Main": tier(level) for level in ("", "_LOD1", "_LOD2")} for i in range(11)
        }
        book = dict(
            groups=study, assembly_sha256=sha(raw), bodies={k: {} for k in ("Lamp", "Lamp_LOD1", "Lamp_LOD2")}
        )
        build = dict(project="Skybridge")
        self.assertEqual(verify_group_entries(build, book, raw)["Lamp_LOD2"], [22, 22, 0])
        self.assertRaises(ValueError, verify_group_entries, build, book, raw + b" ")
        study["9"]["_LOD2"]["members"]["L2"] = "Lamp"
        self.assertRaises(ValueError, verify_group_entries, build, book, raw)

    def test_inner_conflicts_include_other_buildings_for_occlusion(self):
        a = sheet()
        a.normal[:3] = [0.0, 0.0, 1.0]
        a.normal[3:] = [1.0, 0.0, 0.0]
        rgb = np.zeros((4, 4, 3), np.uint8)
        with (
            patch("assembly_contacts.views", return_value=[(64, [(0.0, 0.0)])]),
            patch("assembly_contacts.cross", side_effect=AssertionError),
        ):
            row, observed = inspect({"A": a}, {"A": rgb}, False, ["A"], local_only=True)
            self.assertGreater(len(observed), 0)
            self.assertEqual(row["conflict"], 0)
            self.assertEqual(row["local_conflict"], len(observed))
            self.assertEqual({p[0] for p in observed}, {"A"})
            blocker = sheet()
            blocker.position[:, 2] = 0.5
            _, hidden = inspect({"A": a, "B": blocker}, {"A": rgb, "B": rgb}, False, ["A"], local_only=True)
            self.assertFalse(hidden)


class EndStripTests(unittest.TestCase):
    @staticmethod
    def narrow(width=0.00045):
        from types import SimpleNamespace

        xyz = np.array(
            [
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [2.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [2.0 - width, -0.1, 0.0],
                [3.0, -0.1, 0.0],
                [2.0 - width, 2.0, 0.0],
            ]
        )
        t = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6]])
        return SimpleNamespace(
            tri=t,
            local=xyz,
            world=xyz[t],
            normal=np.tile([0.0, 0.0, 1.0], (3, 1)),
            smoothing=np.zeros(3),
            charts={"UV": np.tile([[0.1, 0.1], [0.12, 0.1], [0.1, 0.12]], (3, 1, 1))},
        )

    def test_preserve_diagonal_seams_without_extra_faces(self):
        from panel_edge import trim

        b = self.narrow()
        op, proof = trim(b, [0, 1], [2])
        self.assertEqual(op.cost, 0)
        self.assertLess(op.error, 1.0e-9)
        self.assertAlmostEqual(op.removed, 0.00045)
        self.assertAlmostEqual(op.vertices[:, :, 0].max(), 1.99955)
        self.assertTrue(np.array_equal(b.charts["UV"][:2], op.corners["UV"]))
        self.assertGreater(proof["uv_drift_at_4096_px"], 0.0)
        self.assertLess(proof["uv_drift_at_4096_px"], 1 / 32)

    def test_non_cover_and_excess_motion(self):
        from panel_edge import trim

        for width in (0.00101, 0.0, -0.1, 0.2):
            self.assertRaises(ValueError, trim, self.narrow(width), [0, 1], [2])
        for attr in ("normal", "world", "smoothing", "charts"):
            b = self.narrow()
            if attr == "normal":
                b.normal[2, 2] = -1.0
            if attr == "world":
                b.world[2, :, 2] = 0.001
            if attr == "smoothing":
                b.smoothing[0] = 2.0
            if attr == "charts":
                b.charts["UV"] *= 7
            self.assertRaises(ValueError, trim, b, [0, 1], [2])
