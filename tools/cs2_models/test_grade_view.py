"""Check the grade geometry independently of the Three.js overlay."""

import unittest
import numpy as np

from grade_view import HEADER, TAGS, compare, diff, measure, row

BASE = np.array(
    [[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 2.0]], [[2.0, 0.0, 0.0], [2.0, 0.0, 2.0], [0.0, 0.0, 2.0]]]
)


class GroundTests(unittest.TestCase):
    def test_diagonal_removed_and_double_surface_union(self):
        data, _ = measure(np.concatenate([BASE, BASE[:1], BASE[:, ::-1]]))
        self.assertEqual(data["flat"], 5)
        self.assertEqual(data["down"], [0, 1, 2])
        self.assertEqual(data["area"], 4)
        self.assertEqual(data["bounds"], [0, 2, 0, 2])
        self.assertEqual(len(data["lines"]), 4)
        for x, z, u, v in data["lines"]:
            self.assertTrue(x == u or z == v)

    def test_section_and_single_tangent_point(self):
        data, _ = measure(
            np.array(
                [
                    [[0.0, -1.0, 0.0], [2.0, 1.0, 0.0], [0.0, 1.0, 2.0]],
                    [[-3.0, 0.0, 7.0], [4.0, 2.0, 8.0], [5.0, 1.0, 9.0]],
                ]
            )
        )
        self.assertEqual(data["crossing"], 1)
        self.assertEqual(data["flat"], 0)
        self.assertEqual(data["bounds"], [-3, 1, 0, 7])
        self.assertEqual(data["lines"], [[0, 10000, 10000, 0]])

    def test_coincident_edge_and_point_on_cut(self):
        data, _ = measure(
            np.array(
                [
                    [[0.0, 0.0, 0.0], [2.0, 0.0, 2.0], [0.0, 1.0, 2.0]],
                    [[0.0, 0.0, 0.0], [1.0, -1.0, 2.0], [3.0, 1.0, 2.0]],
                ]
            )
        )
        self.assertEqual(data["crossing"], 1)
        self.assertEqual(data["lines"], [[0, 0, 20000, 20000]])

    def test_sensitivity_and_missing_ground(self):
        for height in (-1.07e-5, 1.07e-5, 1e-4, 1e-5):
            result, _ = measure(BASE + [0, height, 0])
            self.assertEqual(result["area"], 0)
            self.assertIsNone(result["bounds"])
            self.assertEqual(result["wideArea"], 4)
        above, _ = measure(BASE + [0, 0.001, 0])
        self.assertIsNone(above["bounds"])
        self.assertEqual(above["wideDown"], 0)

    def test_offset_equal_area_must_report_changes(self):
        _, a = measure(BASE)
        _, b = measure(BASE + [0.5, 0, 0])
        self.assertEqual(diff(a, b), [1, 1])
        _, missing = measure(BASE[:, ::-1])
        self.assertEqual(diff(a, missing), [4, 0])

    def test_tiers_and_unchanged_input(self):
        layers = {}
        frames = {}
        for tag in TAGS:
            data, foot = measure(BASE + ([1, 0, 0] if tag == "a1" else [0, 0, 0]))
            layers[tag] = (dict(data, body="a" * 64), foot)
            frames[tag] = {
                "meshes": [
                    dict(
                        kind="Body",
                        triangles=2,
                        sha256="a" * 64,
                        name="Hall" + ("_LOD" + tag[1] if tag[1] != "0" else ""),
                    )
                ]
            }
        full = compare(layers)
        self.assertEqual(full["a1"]["vsInput"], [2, 2])
        self.assertEqual(full["a1"]["vsMain"], [2, 2])
        d = dict(project="Penn", asset="Hall", ground=full, frames=frames)
        item = full["a1"]
        self.assertEqual(len(row(d, "a1", item)), len(HEADER))
        for edits in (dict(body="b" * 64), dict(down=[2]), dict(vsMain=[1, 2]), dict(bounds=[2, 1, 1, 2])):
            with self.assertRaises(ValueError):
                row(d, "a1", dict(item, **edits))
        del layers["a1"]
        self.assertRaises(ValueError, compare, layers)


if __name__ == "__main__":
    unittest.main()
