"""Small manufactured cases for coplanarity and the inspection camera contract."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from depth_check import oriented, correspondence, sample, SEPARATION
from finish_audit import check_physical
from geometry import Mesh, area_uv
from model_report import csv_file
from site_sources import y_up
from surface_edits import replace
from surface_plan import angles
from surface_review import compare, holdouts
from surface_reserve import finish_lod
from surface_choice import Contact
from types import SimpleNamespace
from surface_split import Body, PrecisionError, compatible, stabilize_uv, triangulate, stable_fragments
from shapely.geometry import Polygon
from shapely import union_all, polygons


def sheet(z=0.0, reverse=False):
    xyz = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    indices = np.array([0, 1, 2, 3, 5, 4] if reverse else [0, 1, 2, 3, 4, 5])
    return Mesh(
        np.vstack([xyz, xyz + [0.0, 0.0, z]]),
        indices,
        np.tile([0.0, 0.0, 1.0], (6, 1)),
        np.tile([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]], (2, 1)),
        np.array([3, 3]),
        {},
    )


class ContactTests(unittest.TestCase):
    def test_local_parallel_distance_and_orientation(self):
        self.assertEqual(len(oriented(sheet(SEPARATION * 0.99))), 1)
        for other in (sheet(SEPARATION * 1.01), sheet(reverse=True)):
            self.assertEqual(len(oriented(other)), 0)

    def test_same_position_distinct_uv_and_alpha_identity(self):
        # Identical triangles have no unique mapping back from a clipped virtual mesh.
        original = sheet()
        result = sheet()
        self.assertEqual(correspondence(original, result).tolist(), [-1, -1])
        original.uv[3, 0] = 0.2
        result.uv[3, 0] = 0.3
        self.assertEqual(correspondence(original, result).tolist(), [0, -1])
        self.assertRaises(ValueError, check_physical, original, result, {"cuts": [[[0], [1]]]})
        self.assertRaises(ValueError, check_physical, original, result, {"hidden": [1]})

    def test_each_pixel_counted_once_per_view(self):
        # Two different pair witnesses overlap at the same three pixels.
        coords = np.array([[0.0, 0.0, 1.0], [4.0, 0.0, 1.0], [0.0, 4.0, 1.0]])
        screen = np.tile(coords, (3, 1))
        triangles = np.arange(9).reshape(3, 3)
        uv = np.full((3, 3, 2), 0.25)
        uv[1:, :, 0] = 0.75
        normals = np.zeros((3, 3, 3))
        normals[:, :, 2] = 1.0
        rgb = np.zeros((2, 2, 3), np.uint8)
        depth = np.ones((5, 5))
        pairs = np.array([[0, 1], [0, 2]], np.int32)

        def probe():
            return sample(screen, triangles, uv, normals, rgb, depth, pairs, 0.00025)

        rgb[:, 1, 0] = 11
        self.assertFalse(probe()[1].any())
        rgb[:, 1, 0] = 12
        hits, colour, normal, maximum, coverage = probe()
        self.assertEqual(hits.tolist(), [3, 3])
        self.assertEqual(colour.tolist(), [3, 3])
        self.assertEqual(np.count_nonzero(coverage & 6), 3)
        self.assertEqual(maximum.tolist(), [12, 12])
        self.assertFalse(normal.any())
        normals[1, :, 1] = 0.12
        self.assertEqual(probe()[2].tolist(), [3, 0])
        depth[:] = 1.001
        self.assertFalse(probe()[0].any())

    def test_interior_culling_is_limited_to_the_added_far_fragments(self):
        stats = {"inserted": 2, "symmetric_error_m2": 0.0}
        mesh = SimpleNamespace(
            sizes=np.full(501, 3, dtype=int), indices=np.tile([0, 1, 2], 501), position=np.eye(3)
        )
        for name, ids in (
            ("Body", [500]),
            ("Body_LOD1", [500]),
            ("Body_LOD2", [498]),
            ("Body_LOD2", [499, 500]),
            ("Body_LOD2", [-1]),
            ("Body_LOD2", [501]),
            ("Body_LOD2", [500.0]),
        ):
            with self.subTest(name=name, indices=ids):
                self.assertRaises(ValueError, finish_lod, b"", mesh, name, stats, ids)
        with self.assertRaisesRegex(ValueError, "area"):
            finish_lod(b"", mesh, "Body_LOD2", stats, [500])

    def test_long_wall_splits_at_non_contiguous_sections(self):
        # A gable meets two isolated pairs of panels on one large wall.
        c = object.__new__(Contact)
        c.body = SimpleNamespace(
            tri=np.array(
                [
                    [0, 1, 2],
                    [1, 3, 2],
                    [3, 4, 2],
                    [4, 5, 2],
                    [5, 6, 2],
                    [7, 8, 9],
                    [8, 10, 9],
                    [10, 11, 9],
                    [12, 13, 14],
                ]
            )
        )
        c.ring = np.array([0] * 8 + [1])
        c.pairs = np.array([[0, 8], [1, 8], [5, 8], [6, 8]])
        c.contacts = {(0, 1): list(range(4))}
        c.complete = np.ones(9, bool)
        c.cache = {}
        c.refine = True
        c.order = np.arange(9)
        c.start = np.array([0, 8, 9])
        groups = []

        def verify(active, ids, rows):
            groups.append(list(active))
            self.assertEqual(ids[:, 0].tolist(), list(active))
            return [], len(rows), 0

        c.cut_charts = verify
        self.assertEqual(c.cut(0, [1]), ([], 4, 0))
        self.assertEqual(groups, [[0, 1], [5, 6]])

    def test_chart_seam_and_export_precision(self):
        tex = np.array([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], [[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]]])
        xyz = np.concatenate([tex, np.ones((2, 3, 1))], axis=2)
        uv = tex.copy()

        def valid(far=False, smoothing=(0, 0)):
            return compatible(tex, xyz, {"UV": uv}, np.asarray(smoothing), far)

        self.assertTrue(valid())
        self.assertFalse(valid(True, (0, 1)))
        uv[1, 1, 0] -= 2.0e-7
        self.assertFalse(valid())
        self.assertTrue(valid(True))
        uv[1, 1, 0] -= 1.0e-5
        self.assertFalse(valid(True))
        uv[:] = tex
        xyz[1, 1, 2] += 1.0e-6
        self.assertFalse(valid(True))

    def test_sliver_before_and_after_transform(self):
        xyz = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 3.0e-6, 0.0]]])
        near = np.repeat(xyz, 4, axis=0)
        near[1, 2, 1] = 1.0e-6
        near[2, 2, 1] = 0
        far = near.copy()
        far[3, :, 1] += 128.0
        self.assertEqual(stable_fragments(near, far).tolist(), [True, False, False, False])
        self.assertEqual(stable_fragments(far, near).tolist(), [True, False, False, False])

    def test_removed_strip_still_requires_bounded_displacement(self):
        # Long, thin coverage errors can still leave a visible corner.
        def trim(width, delta):
            b = object.__new__(Body)
            b.local = np.array([[0.0, 0.0, 0.0], [width, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0 - delta, 0.0]])
            b.tri = np.array([[0, 1, 2], [0, 1, 3]])
            b.world = b.local[b.tri]
            b.normal = np.array([[0.0, 0.0, 1.0]] * 2)
            b.charts = {"UV": b.world[:, :, :2], "Normal": np.broadcast_to(b.normal[:, None], (2, 3, 3))}
            b.stabilize = False
            b.trim_fragments = True
            return b.cut([0], [1])

        result = trim(1.0, 1.0e-6)
        self.assertEqual(len(result.vertices), 0)
        self.assertAlmostEqual(result.error, 5.0e-7, places=12)
        with self.assertRaisesRegex(PrecisionError, "Visible edge displacement"):
            trim(0.01, 6.0e-6)

    def test_cutout_triangulation_does_not_fill_hole(self):
        region = Polygon([(0, 0), (4, 0), (4, 4), (0, 4)], holes=[[(1, 1), (3, 1), (3, 3), (1, 3)]])
        t = triangulate(region)
        self.assertAlmostEqual(union_all(polygons(t)).symmetric_difference(region).area, 0)
        self.assertAlmostEqual(abs(area_uv(t)).sum(), 12)

    def test_new_uv_can_move_only_one_float_step(self):
        uv = np.array([[[0.25, 0.5], [0.75, 0.5], [0.5, 0.500000001]]])
        old = uv.copy()
        stabilize_uv(uv, np.array([[True, True, False]]))
        self.assertTrue(np.array_equal(uv[0, :2], old[0, :2]))
        self.assertTrue((area_uv(uv.astype(np.float32).astype(float)) > 0).all())
        self.assertLessEqual(abs(uv - old).max(), np.spacing(np.float32(0.5)))
        locked = old.copy()
        stabilize_uv(locked, np.ones((1, 3), bool))
        self.assertTrue(np.array_equal(locked, old))

    def test_source_is_pinned_before_parsing(self):
        self.assertRaises(ValueError, replace, b"wrong", "A", dict(before="0" * 64, stem="A"))


class ReviewTests(unittest.TestCase):
    def test_view_sets_and_underside(self):
        for bridge, num, extra in [(False, 57, 96), (True, 82, 144)]:
            views = [v for _, group in angles(bridge) for v in group]
            self.assertEqual(len(set(views)), num)
            self.assertEqual(len(set(holdouts(bridge))), extra)
            self.assertFalse(set(views).intersection(holdouts(bridge)))
            self.assertEqual(any(h < 0 for a, h in views), bridge)
            self.assertEqual(any(h < 0 for a, h in holdouts(bridge)), bridge)

    def test_depth_and_silhouette_fail_separately(self):
        old = np.array([[-np.inf, 1.0, 1.0, 1.0, 1.0]])
        new = np.array([[0.0, -np.inf, 1.0005, 1.002, 1.0]])
        result = compare(old, new, 0.001)
        self.assertEqual(result[:4], (4, 1, 1, 1))
        self.assertAlmostEqual(result[-1], 0.002)

    def test_axes(self):
        self.assertEqual(y_up([2.0, 3.0, 5.0]), [2.0, 5.0, -3.0])

    def test_csv_numbers_and_formula_rejection(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "demo.csv"
            csv_file(path, [["X", "Y"], [-0.25, 0.0]])
            self.assertIn("-0.25", path.read_text(encoding="utf-8-sig"))
            for key in ("=formula", "+calc", "-calc", "@demo"):
                self.assertRaises(ValueError, csv_file, path, [[key]])


if __name__ == "__main__":
    unittest.main()
