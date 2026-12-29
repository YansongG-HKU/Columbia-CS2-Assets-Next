"""Synthetic defects in per-corner frame data and numeric precision."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from import_precision import position_profile, smoothing, uv_profile
from precision_table import COLUMNS, REQUIRED, passed, verify_table
from static_fbx import Node, prop
from tangent_frames import corrected, missing, validate, channels


class FrameTests(unittest.TestCase):
    def setUp(self):
        self.q = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
        self.uv = self.q[0, :, :2].copy()
        self.normals = np.tile([0.0, 0.0, 1.0], (3, 1))
        self.values = [
            np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
            np.array([[0.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        ]

    def test_mirrored_triangle_keeps_handedness_and_authored_neighbors(self):
        for sign in (1.0, -1.0):
            updated, bad = corrected(self.q, self.uv * [sign, 1], self.normals, self.values)
            np.testing.assert_array_equal(bad, [True, False, False])
            np.testing.assert_allclose(updated[0][0], [sign, 0, 0])
            np.testing.assert_allclose(updated[1][0], [0, 1, 0])
            for before, after in zip(self.values, updated, strict=True):
                np.testing.assert_array_equal(before[1:], after[1:])
                np.testing.assert_array_equal(before[0], np.zeros(3))
            with self.assertRaisesRegex(ValueError, "missing"):
                corrected(self.q, self.uv, self.normals, updated)

    def test_inconsistent_or_ambiguous_data_fails_closed(self):
        with self.assertRaises(ValueError):
            channels(Node("Geometry", children=[Node("LayerElementTangent")]))
        self.assertIsNone(channels(Node("Geometry")))
        with self.assertRaises(ValueError):
            corrected(self.q, self.uv * 0, self.normals, self.values)
        bad = deepcopy(self.values)
        bad[0][0, 0] = 1.0e-9
        with self.assertRaises(ValueError):
            corrected(self.q, self.uv, self.normals, bad)
        bad[0][0, 0] = 1.0
        with self.assertRaises(ValueError):
            missing(bad)

    def test_manifest_chain(self):
        edit = dict(before="a", after="b", faces=1, corners=1)
        result = dict(
            details=dict(tangent_frames=edit, surface_finish={"intermediate_sha256": "b"}),
            changes=["restore_tangent_pairs"],
            output_sha256="c",
        )
        book = dict(families=dict(A=dict(meshes=dict(A=result))))
        with patch("tangent_frames.recipes", return_value={"A": deepcopy(edit)}):
            self.assertEqual(validate(book), {"A"})
            result["details"]["surface_finish"]["intermediate_sha256"] = "c"
            with self.assertRaises(ValueError):
                validate(book)
            result["details"].pop("surface_finish")
            result["output_sha256"] = "b"
            self.assertEqual(validate(book), {"A"})
            result["changes"].append("restore_tangent_pairs")
            with self.assertRaises(ValueError):
                validate(book)

    def test_smoothing_must_match_geometry(self):
        node = Node(
            "Geometry",
            children=[
                Node(
                    "LayerElementSmoothing",
                    children=[Node("MappingInformationType", [prop("ByPolygon")]), Node("Smoothing", [b"i"])],
                )
            ],
        )
        node.children[0].children[1].put([1, 2, 3])
        self.assertEqual(smoothing(node, 3), 1)
        with self.assertRaises(ValueError):
            smoothing(node, 2)

    def test_rounding_is_applied_before_linear_transform(self):
        p = self.q.copy() + [2**26, 0.0, 0.0]
        m = position_profile(p, np.eye(3) * 0.001)
        self.assertEqual(m["collapsed_position32"], 1)
        self.assertAlmostEqual(m["shortest_edge_um"], 1000.0)
        self.assertEqual(position_profile(self.q, np.eye(3))["collapsed_position32"], 0)

    def test_half_is_advisory_and_single_is_blocking(self):
        initial = dict.fromkeys(REQUIRED, 0)
        samples = (self.uv * (1.0e-5, 1) + [0.5, 0]).reshape(1, 3, 2)
        good = uv_profile(samples)
        self.assertEqual(good["hypothetical_collapsed_uv16"], 1)
        passed(initial | good)
        bad = uv_profile((self.uv * (1.0e-9, 1) + [0.5, 0]).reshape(1, 3, 2))
        self.assertEqual(bad["collapsed_uv32"], 1)
        with self.assertRaises(ValueError):
            passed(initial | bad)
        for key in REQUIRED:
            with self.assertRaises(ValueError):
                passed(initial | {key: 1})

    def test_report_scope_and_stale_placement(self):
        r = dict.fromkeys(COLUMNS, "0")
        r.update(
            project="Chicago",
            placement="",
            path="A.fbx",
            output_sha256="a",
            triangles="1",
            shortest_edge_um="3",
            minimum_altitude_um="2",
        )
        extra = {**r, "placement": "B", "output_sha256": "b"}
        expected = {("Chicago", "", "A.fbx"): "a", ("Chicago", "B", "A.fbx"): "b"}
        verify_table([r, extra], expected)
        for bad in (
            [],
            [r],
            [r, r, extra],
            [r, {**extra, "output_sha256": "a"}],
            [r, {**extra, "missing_tangent_pairs": "2"}],
        ):
            with self.assertRaises(ValueError):
                verify_table(bad, expected)


if __name__ == "__main__":
    unittest.main()
