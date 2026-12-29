"""The experimental shading mode cannot substitute for a Blender result or cross project boundaries."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from model_report import readback
from normal_table import compare_counts
from point_review import FIELDS, FORMAT, risk, table, verify


class DirectionTests(unittest.TestCase):
    def test_flags_are_a_union_of_faces_not_a_sum_of_corners(self):
        faces = np.array([[0.0, 0.0, 1.0]] * 4)
        corners = faces.repeat(3, axis=0)
        points = corners.copy()
        points[0:3] = [0, 0, -1]
        points[3:6] = [1, 0, 0]
        points[6] = [0.6, 0, -0.8]
        self.assertEqual(
            risk(points, corners, faces), dict(against_face=[0, 2], all_tangent=[1], against_authored=[0])
        )
        self.assertEqual(risk(corners, corners, faces), dict.fromkeys(FIELDS, []))
        with self.assertRaises(ValueError):
            risk(points[:-1], corners, faces)
        with self.assertRaises(ValueError):
            risk(points[:, :2], corners, faces)
        points[0, 0] = np.nan
        with self.assertRaises(ValueError):
            risk(points, corners, faces)

    def setUp(self):
        self.h = "3" * 64
        self.rel = "Buildings/Church.fbx"
        self.row = dict(
            path=self.rel,
            placement="",
            sha256=self.h,
            triangles=4,
            corner_min=0.95,
            ids=dict(against_face=[0, 2], all_tangent=[1], against_authored=[0]),
        )
        self.report = dict(
            project="Next", format=FORMAT, editor="untested", blender=[4, 5, 18], files=[self.row]
        )
        self.target = {("Next", "", self.rel): self.h}
        self.record = dict(
            project="Next",
            path=self.rel,
            placement="",
            output_sha256=self.h,
            corners="12",
            blender_minimum_dot="0.95",
        )
        self.ref = dict(triangles=4, min_corner_face_cos=0.95, changed_normals_1deg=0)
        self.blender = dict(
            project="Next",
            stage="readback",
            revision="a",
            complete=True,
            failures=[],
            pending=[],
            blender=[4, 5, 18],
            paths={self.rel: {"sha256": self.h}},
            results={self.h: self.ref},
        )

    def test_strict_identity_and_bounded_face_indices(self):
        self.assertEqual(verify(self.report, "Next", self.target)[0][-4:], [2, 1, 1, 3])
        for wrong in ("abc", [4, 5], [4, False, 1], [-1, 5, 6], [4.0, 5.0, 18.0]):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                verify(dict(self.report, blender=wrong), "Next", self.target)
        for indices in ([0, 0], [1, 0], [-1], [False], [4], [1.0], None):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                verify(
                    dict(
                        self.report, files=[dict(self.row, ids=dict(self.row["ids"], against_face=indices))]
                    ),
                    "Next",
                )
        for fields in (
            dict(placement="Campus"),
            dict(corner_min=0),
            dict(corner_min=float("nan")),
            dict(corner_min=True),
            dict(sha256="0"),
            dict(triangles=0),
            dict(placement=None),
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                verify(dict(self.report, files=[dict(self.row, **fields)]), "Next")
        for wrong in (
            dict(project="Penn"),
            dict(editor="verified"),
            dict(files=[self.row, self.row]),
            dict(files=[]),
        ):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                verify(dict(self.report, **wrong), "Next", self.target)

    def test_bind_independent_blender_record(self):
        def run(report=self.report, reference=self.blender, measurements=self.record):
            return table({"Next": report}, [measurements], {"Next": reference})

        self.assertEqual(run()[1][-1], 3)
        for wrong in (
            dict(project="Penn"),
            dict(blender=[4, 5, 17]),
            dict(complete=False),
            dict(paths={}),
            dict(results={}),
        ):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                run(reference=dict(self.blender, **wrong))
        for wrong in (dict(triangles=5), dict(min_corner_face_cos=0.85), dict(changed_normals_1deg=1)):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                run(reference=dict(self.blender, results={self.h: dict(self.ref, **wrong)}))
        for wrong in (dict(corners="9"), dict(blender_minimum_dot="0.3"), dict(output_sha256="5" * 64)):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                run(measurements=dict(self.record, **wrong))
        with self.assertRaises(ValueError):
            table({"Next": self.report}, [self.record, self.record], {"Next": self.blender})
        with self.assertRaises(ValueError):
            table({"Next": self.report}, [self.record], {"Columbia": self.blender})

    def test_assembly_has_own_pose_hash_and_baseline(self):
        report = dict(self.report, project="Chicago", files=[self.row, dict(self.row, placement="Court")])
        primary = {"Chicago": dict(self.blender, project="Chicago")}
        rows = [dict(self.record, project="Chicago", placement=p) for p in ("", "Court")]
        aux = dict(
            revision="a", blender=[4, 5, 18], files={"Court/" + self.rel: dict(self.ref, sha256=self.h)}
        )
        self.assertEqual(len(table({"Chicago": report}, rows, primary, aux)), 3)
        for invalid in (None, dict(aux, revision="old"), dict(aux, files={}), dict(aux, blender=[4, 5, 17])):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                table({"Chicago": report}, rows, primary, invalid)

    def test_csvs_use_full_key(self):
        mesh = dict(self.record, triangles="4")
        other = dict(mesh, placement="Court", triangles="2")
        normals = [self.record, dict(self.record, placement="Court", corners="6")]
        compare_counts(normals, [other, mesh])
        for wrong in (
            [other],
            [mesh, mesh],
            [mesh, dict(other, triangles="4")],
            [mesh, dict(other, output_sha256="f" * 64)],
        ):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                compare_counts(normals, wrong)

    def test_earlier_blender_report_without_corner_check_cannot_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)

            def check(record):
                (folder / "blender-readback.json").write_text(
                    json.dumps(dict(self.blender, results={self.h: record})), encoding="utf8"
                )
                return readback(folder, dict(project="Next", revision="a"), {self.rel: self.h})

            self.assertEqual(check(self.ref), {self.rel: self.ref})
            for value in (None, True, 0, -0.2, 1.1):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    check(dict(self.ref, min_corner_face_cos=value))
            with self.assertRaises(ValueError):
                check(dict(triangles=4, changed_normals_1deg=0))


if __name__ == "__main__":
    unittest.main()
