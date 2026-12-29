"""Measure deliberately small obstructions and narrow joints without using the project meshes."""

import unittest
import numpy as np

from bridge_paths import trace, clipped


def panel(a, b, y, z0=-2, z1=2):
    p = np.array([[a, y, z0], [a, y, z1], [b, y, z1], [b, y, z0]], float)
    return p[[[0, 1, 2], [0, 2, 3]]]


def measure(floor, *others, reverse=False):
    items = [("body", 0, floor)] + [("prop", i, q) for i, q in enumerate(others, 1)]
    start, end = (0, 0, 0), (5, 0, 0)
    if reverse:
        start, end = end, start
    return trace(items, start, end)


class PathTests(unittest.TestCase):
    def test_vertical_face_is_an_obstacle_without_footprint(self):
        # Thin upright panels have no projected area but must still intersect the test box.
        wall = np.array([[[1, 0, -0.2], [1, 3, -0.2], [1, 2, 0.3]]])
        result = measure(panel(0, 5, 0), wall)
        self.assertTrue(result["blocked"])
        self.assertEqual(result["ceiling"]["mesh"], "prop")
        self.assertEqual(result["sides"], [0, 0])
        self.assertEqual(result["missing_area"], 0)
        self.assertFalse(measure(panel(0, 5, 0), wall + [0, 0, 3])["blocked"])

    def test_sills_backed_on_lower_level_or_open(self):
        floor = np.concatenate([panel(0, 2, 0), panel(2.002, 5, 0)])
        a = measure(floor)
        b = measure(np.concatenate([floor, panel(0, 5, -0.12)]))
        self.assertEqual(a["missing_area"], 0.003)
        self.assertEqual(a["gaps"], b["gaps"])
        self.assertIsNone(a["backing"])
        self.assertEqual(b["backing"], 0.12)
        self.assertEqual(b["gaps"][0][:2], [[2.0, 0.0, -0.75], [2.002, 0.0, 0.75]])
        self.assertIsNone(measure(np.concatenate([floor, panel(0, 2.001, -0.12)]))["backing"])

    def test_thin_ground_detail_and_overhead(self):
        floor = np.concatenate([panel(0, 5, 0), panel(1, 2, 0.00300015)])
        r = measure(floor, panel(1.5, 2, 2.1), panel(0, 5, 1, 1.2, 1.24))
        self.assertFalse(r["blocked"])
        self.assertEqual(r["ceiling"]["height"], 2.1)
        self.assertEqual(r["max_floor_error"], 0.003)
        self.assertEqual(r["sides"], [None, 1.2])
        self.assertEqual(measure(floor, panel(1, 2, 1, 1.2, 1.24), reverse=True)["sides"], [1.2, None])
        self.assertTrue(measure(floor, panel(1, 2, 0.0031))["blocked"])

    def test_relative_height_on_ramps_and_sideways(self):
        floor = panel(0, 10, 0)
        floor[:, :, 1] = 0.05 * floor[:, :, 0]
        roof = panel(0, 10, 2.35)
        for q in range(4):
            basis = np.linalg.matrix_power(np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]]), q)
            r = trace(
                [("body", 0, floor @ basis), ("Gls", 1, roof @ basis)],
                (0, 0, 0),
                np.array([10, 0.5, 0]) @ basis,
            )
            self.assertTrue(r["blocked"])
            self.assertEqual(r["ceiling"]["height"], 1.85)
            self.assertEqual(r["grade"], 0.05)
            self.assertEqual(r["missing_area"], 0)

    def test_corners_and_missing_or_reversed_deck(self):
        deck = panel(0, 5, 0)
        r = trace([("body", 0, deck)], (0, 0, 0), (5, 0, 0), False, True)
        self.assertEqual(r["missing_area"], 0.75 * 1.5)
        self.assertEqual(measure(deck[:, ::-1])["missing_area"], 7.5)
        with self.assertRaises(ValueError):
            trace([], (0, 0, 0), (0, 0, 0))
        with self.assertRaises(ValueError):
            trace([], (0, 0, 0), (1, 1, 0), True)
        self.assertFalse(len(clipped(deck[0], 1, 1, 1)))


if __name__ == "__main__":
    unittest.main()
