"""Synthetic windows beyond the near screen, deep courtyards and incomplete shells."""

from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np
import trimesh
from exposure import outlook
from pane_views import enclosed, measure, validate, VIEWS, DENSE


def mesh(xyz):
    return SimpleNamespace(
        position=xyz.reshape(-1, 3), indices=np.arange(xyz.size // 3), sizes=np.full(len(xyz), 3)
    )


class SightLines(unittest.TestCase):
    def setUp(self):
        self.pane = np.array([[[-0.2, -0.2, 0.0], [0.2, -0.2, 0.0], [0, 0.2, 0]]])
        self.walls = np.array(trimesh.creation.box().triangles)
        self.opaque = np.array([[[-2000.0, -2000.0, 1.132], [2000.0, -2000.0, 1.132], [0, 2000.0, 1.132]]])

    def test_deep_occlusion_after_passing_near_test(self):
        win = mesh(self.pane)
        self.assertFalse(outlook(mesh(self.opaque), win)["no_upper_witness_faces"])
        for body in (self.opaque, self.opaque[:, ::-1]):
            info = measure(mesh(body), win)
            self.assertEqual(info["rays"], [0])
            self.assertEqual(info["largest"], [[0, 0.08]])
            self.assertFalse(info["inside"])
        self.assertEqual(measure(mesh(-self.opaque), win)["rays"], [1])

    def test_courtyard_can_have_an_oblique_exit(self):
        fence = self.opaque.copy()
        fence[:, :, :2] /= 1000.0
        record = measure(mesh(fence), mesh(self.pane))
        self.assertGreater(record["rays"][0], len(DENSE))
        self.assertEqual(record["unresolved"], 0)

    def test_enclosure_needs_every_corner_and_closed_outward_winding(self):
        q = np.vstack([self.pane, self.pane + [0, 0, 0.49995], self.pane + [0, 0, 0.5], self.pane.copy()])
        q[-1, 0, 0] = -0.6
        self.assertEqual(enclosed(self.walls, q, [0, 1, 2, 3]), [[0, 0, 12, 0.3]])
        for broken in (self.walls[:-1], self.walls[:, ::-1]):
            self.assertEqual(enclosed(broken, q, [0]), [])
        self.assertFalse(measure(mesh(self.walls), mesh(self.pane), True)["inside"])

    def test_concave_wall_excludes_crossings_even_with_all_corners_inside(self):
        contour = np.array([[0.0, 0.0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]])
        faces = np.array([[0, 1, 3], [1, 2, 3], [0, 3, 5], [3, 4, 5]])
        wall = trimesh.creation.extrude_triangulation(contour, faces, 1.0)
        self.assertTrue(wall.is_volume and not wall.is_convex)
        panes = np.array(
            [
                [[0.2, 0.2, 0.5], [1.7, 0.2, 0.5], [0.2, 0.7, 0.5]],
                [[0.2, 0.2, 0.5], [1.8, 0.8, 0.5], [0.8, 1.8, 0.5]],
                [[1.1, 1.1, 0.5], [1.5, 1.1, 0.5], [1.1, 1.5, 0.5]],
            ]
        )
        observations = enclosed(wall.triangles, panes, [0, 1, 2])
        self.assertEqual([r[0] for r in observations], [0])
        self.assertTrue(0.0001 < observations[0][3] <= 0.2)

    def test_live_and_serialized_opacity_match(self):
        import json
        from window_cull import opaque

        for low, valid in [(255, True), (254, False), (0, False)]:
            meta = dict(mode="RGBA", range=((0, 9), (75, 80), (0, 30), (low, 255)), clipped=0)
            self.assertEqual(opaque(meta), valid)
            self.assertEqual(opaque(json.loads(json.dumps(meta))), valid)
        self.assertFalse(opaque(dict(mode="RGB", range=[[0, 255]] * 3, clipped=1)))

    def test_cull_proof_and_output_binding(self):
        import json
        from unittest.mock import patch
        from pack import sha
        import window_cull as operations

        entry = dict(before="source", after="final", color="rgb", body="solid", main="room")
        rec = dict(entry, original=4, retained=3, removed=1, area_m2=0.005, enclosures=[[3, 0, 12, 0.01]])
        digest = sha(json.dumps(rec, sort_keys=True, separators=(",", ":")).encode())
        plan = dict(entry, project="Fixture", remove=[3], proof_sha256=digest)
        files = {
            "A_LOD2.fbx": "solid",
            "A_LOD2_Win.fbx": "final",
            "A_Win.fbx": "room",
            "A_BaseColor.png": "rgb",
        }
        index = dict(project="Fixture", files={k: {"sha256": v} for k, v in files.items()})
        with patch.dict(operations.PLANS, {"A_LOD2": plan}, clear=True):
            operations.verify_delivery(index, {"A_LOD2": rec})
            for bad in (
                {},
                {"A_LOD2": dict(rec, area_m2=0.004)},
                {"A_LOD2": dict(rec, enclosures=[[2, 0, 12, 0.01]])},
            ):
                with self.assertRaises(ValueError):
                    operations.verify_delivery(index, bad)
            index["files"]["A_LOD2.fbx"]["sha256"] = "other"
            with self.assertRaises(ValueError):
                operations.verify_delivery(index, {"A_LOD2": rec})

    def test_inconsistent_counts_and_codes_fail(self):
        info = measure(mesh(self.walls), mesh(self.pane))
        self.assertEqual(len(VIEWS), len(set(VIEWS)))
        self.assertEqual(len(VIEWS), 324)

        def check(data, ids=(0,)):
            return validate(data, {"hidden": list(ids)}, {"triangles": 12}, {"triangles": 1})

        self.assertEqual(check(info)["inside"], 1)
        with self.assertRaises(ValueError):
            check(info, ())
        for k, bad in [
            ("rays", [len(VIEWS) * len(DENSE) + 1]),
            ("inside", [[0, 1, 12, 0.3]]),
            ("largest", [[0, 12.0]]),
            ("cutout", True),
            ("unresolved", 1),
        ]:
            corrupt = deepcopy(info)
            corrupt[k] = bad
            with self.assertRaises(ValueError):
                check(corrupt)
