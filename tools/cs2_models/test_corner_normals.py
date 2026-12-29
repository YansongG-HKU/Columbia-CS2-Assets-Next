"""Regressions for local and post-import shading at individual triangle corners."""

import unittest
from unittest.mock import patch

import numpy as np

import corner_normals as repair
from import_precision import facing
from normal_table import COLUMNS, counts, recipes, required, verify_table
from replay import next_size, PART_SIZE


class Shading(unittest.TestCase):
    def setUp(self):
        self.t = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
        self.faces = repair.directions(self.t)

    def test_positive_mean_is_insufficient(self):
        source = self.faces.copy()
        source[1] = [0.8, 0, -0.6]
        self.assertGreater(repair.alignment(self.t, source).mean(), 0)
        with self.assertRaises(ValueError):
            facing(self.t, source)
        result, mask = repair.flip_component(self.faces, source)
        self.assertEqual(mask.tolist(), [False, True, False])
        np.testing.assert_array_equal(result[~mask], source[~mask])
        np.testing.assert_allclose(result[1], [0.8, 0, 0.6])
        self.assertGreater(min(facing(self.t, result)), 0.59)
        np.testing.assert_array_equal(repair.flip_component(self.faces, result)[0], result)

    def test_nearly_tangent_roundtrip(self):
        source = self.faces.copy()
        source[0] = [0.0, 1.0, 0.0]
        source[1] = [1.0, 0.0, 0.001]
        with self.assertRaises(ValueError):
            facing(self.t, source)
        result, mask = repair.clearance(self.faces, source)
        self.assertEqual(mask.tolist(), [True, True, False])
        np.testing.assert_allclose(np.linalg.norm(result, axis=1), 1)
        self.assertGreater(min(facing(self.t, result)), 0.01999)
        self.assertGreater(result[0, 1], 0.999)
        self.assertGreater(result[1, 0], 0.999)
        np.testing.assert_array_equal(result[2], source[2])

    def test_flipped_winding_and_rounding(self):
        with self.assertRaises(ValueError):
            facing(self.t[:, ::-1], self.faces)
        # The local x range vanishes in FP32.
        shifted = self.t + [1e9, 0.0, 0.0]
        self.assertTrue((repair.alignment(shifted, self.faces) == 1).all())
        with self.assertRaises(ValueError):
            facing(shifted, self.faces)

    def test_pinned_recipes(self):
        plans = recipes()
        self.assertEqual(len(plans), 29)
        self.assertEqual(sum(p["negative"] for p in plans.values()), 1767)
        self.assertEqual(sum(p["reserve"] for p in plans.values()), 1677)
        self.assertEqual(sum(p["corners"] for p in plans.values()), 3872)
        for stem, note in plans.items():
            final = note.get("finished", note["after"])
            self.assertNotEqual(note["before"], final)
            for h, expected in [(final, True), (note["before"], False)]:
                self.assertIs(required({"files": {"root/" + stem + ".fbx": {"sha256": h}}}), expected)
        self.assertEqual({k for k, p in plans.items() if "finished" in p}, {repair.LIBRARY})

    def test_rebind_and_unknown(self):
        note = dict(before="a" * 64, after="b" * 64, negative=1, corners=1, faces=1, reserve=0, tangent=False)
        row = dict(
            details={"corner_normals": note}, changes=["align_corner_normals"], output_sha256=note["after"]
        )
        data = {"families": {"Body": {"meshes": {"Body": row}}}}
        with self.assertRaises(ValueError):
            repair.validate(data)
        with patch.object(repair, "recipes", return_value={"Body": note}):
            repair.validate(data)
            row["output_sha256"] = "c" * 64
            with self.assertRaises(ValueError):
                repair.validate(data)
            row["details"]["surface_finish"] = {"intermediate_sha256": note["after"]}
            repair.validate(data)
            row["changes"].append("align_corner_normals")
            with self.assertRaises(ValueError):
                repair.validate(data)

    def test_measurements_include_options(self):
        h = "9" * 64
        expected = {("Chicago", "G", "B/B_LOD1.fbx"): h}
        row = dict(
            zip(COLUMNS, ["Chicago", "G", "B/B_LOD1.fbx", h, 6, 1, 0.8, 0.75, *counts(None)], strict=True)
        )
        verify_table([row], expected)
        for other in (
            [],
            [row, row],
            [dict(row, output_sha256="0" * 64)],
            [dict(row, placement="")],
            [dict(row, minimum_dot32="nan")],
            [dict(row, blender_minimum_dot=0)],
            [dict(row, minimum_dot=0.01)],
            [dict(row, corners=7)],
            [dict(row, changed_normals=1)],
        ):
            with self.assertRaises(ValueError):
                verify_table(other, expected)

    def test_reused_blocks(self):
        for project, amount in [("Chicago", 0), ("Columbia", 1), ("Penn", 4)]:
            for part in range(amount):
                self.assertEqual(next_size(project, part), PART_SIZE)
            self.assertEqual(next_size(project, amount), 4 * 1024**2)
        self.assertEqual(next_size("Next", 0), PART_SIZE)
        self.assertEqual(next_size("Skybridge", 0), PART_SIZE)


if __name__ == "__main__":
    unittest.main()
