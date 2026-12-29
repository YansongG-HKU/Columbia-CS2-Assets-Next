"""Small synthetic failures for the offline native asset path. No game or model checkout needed."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import shapely

from assessment import room_mapping, room_registration
from coincidence import intersecting, positive_intersection, room_precision, sheet_contact
from geometry import Mesh, area_uv, edge_diagnostics, split_quads
from glass_join import ribbon
from pane_partition import clip_triangles, inset
from pipeline import classify, counts, groups
from scope import CAMPUS, select_inputs
from sheet_uv import profile
from support import front_support, points, trace
from textures import ROLES, bindings, exclusive, forward_normals, write_once


def square(z=0.0):
    vertices = np.array([[0.0, 0.0, z], [2.0, 0.0, z], [2.0, 2.0, z], [0.0, 2.0, z]])
    ids = np.array([0, 1, 2, 0, 2, 3])
    tex = 0.02 + 0.05 * vertices[ids, :2]
    return Mesh(vertices, ids, np.tile([0.0, 0.0, 1.0], (6, 1)), tex, np.array([3, 3]), {})


class MeshChecks(unittest.TestCase):
    def test_native_meshes_not_counted_as_body(self):
        files = {
            "A" + tag + sub: {"after": {"triangles": n}}
            for tag in ("", "_LOD1", "_LOD2")
            for sub, n in (("", 500), ("_Win", 1500), ("_Gls", 10))
        }
        self.assertEqual(counts(files, "after"), ([500] * 3, [2010] * 3))
        self.assertEqual(classify("NA_GardenShrubBed_01", "Skybridge"), "prop")
        self.assertEqual(classify("NA_HighTruss_32m", "Skybridge"), "bridge")
        self.assertEqual(classify("RosenwaldWalker", "Chicago"), "building")
        self.assertEqual(classify("Rosenwald_GeologistMotto", "Chicago"), "prop")

    def test_three_tiers_and_association(self):
        names = ["f/A.fbx", "f/A_LOD1.fbx", "f/A_LOD2.fbx", "f/A_Win.fbx"]
        self.assertEqual(list(groups(names))[0][1], "A")
        for other in (names[:-2], names + ["f/B_Gls.fbx"], names + ["f/B.fbx"]):
            with self.assertRaises(ValueError):
                list(groups(other))

    def test_short_diagonal_and_invalid_quad(self):
        verts = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 3.0, 0.0], [0.0, 1.0, 0.0]])
        tri = split_quads(verts, np.array([4]))
        self.assertEqual(set(tri[0]) & set(tri[1]), {1, 3})
        with self.assertRaises(ValueError):
            split_quads(np.zeros((4, 3)), np.array([4]))

    def test_area_not_a_shared_edge(self):
        w = square()
        tri = w.position[w.indices.reshape(-1, 3)]
        self.assertFalse(intersecting(tri))
        # Mathematically adjacent triangles can differ by a few ULPs.
        b = tri[1, :, :2] - [0.0, 2.0e-15]
        self.assertFalse(positive_intersection(tri[:1, :, :2], b[None])[0])
        self.assertFalse(intersecting(np.stack([tri[0], tri[0] + [0.0, 0.0, 2.0e-6]])))
        clash = intersecting(np.stack([tri[0], tri[0, ::-1]]))
        self.assertEqual(len(clash), 1)
        self.assertAlmostEqual(clash[0][2], 2.0)
        self.assertFalse(clash[0][3])
        w.indices[3:] = w.indices[:3]
        with self.assertRaises(ValueError):
            sheet_contact(w, "buried")

    def test_metric_sheet_and_closed_bend(self):
        outer = np.array([[[x, y, 0.0], [x, y, 2.0]] for x, y in ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0))])
        xyz, faces = ribbon(outer, 0.012)
        stats = edge_diagnostics(faces)
        self.assertEqual(
            sum(stats[k] for k in ("boundary_edges", "overconnected_edges", "orientation_conflicts")), 0
        )
        self.assertFalse(intersecting(xyz[faces]))
        self.assertTrue(np.any(np.isclose(xyz[:, 0], 0.988) & np.isclose(xyz[:, 1], 0.012)))
        w = square()
        p = w.position[w.indices.reshape(-1, 3)]
        uv = w.uv.reshape(-1, 3, 2)
        self.assertEqual(profile(p, uv)["max_stretch"], 1.0)
        self.assertEqual(profile(p, uv * [1.0, 3.0])["max_stretch"], 3.0)
        self.assertEqual(profile(p, uv * [0.0, 1.0])["collapsed"], 2)

    def test_clipping_keeps_world_and_texture_winding(self):
        points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        xyz = np.column_stack([points, np.zeros(3)])
        clipped = shapely.Polygon(points).difference(shapely.box(0.1, 0.1, 0.3, 0.3))
        derived, chart, loss = clip_triangles(clipped, points, xyz, 0.1 * points + 0.02, 0.00001)
        self.assertAlmostEqual(loss, 0.0)
        self.assertAlmostEqual(float(area_uv(derived[:, :, :2]).sum()), 0.46)
        np.testing.assert_allclose(chart, 0.1 * derived[:, :, :2] + 0.02)
        self.assertTrue((area_uv(chart) > 0).all())
        np.testing.assert_allclose(
            inset(chart[:1], chart[1:], np.repeat(chart[:1], len(chart) - 1, axis=0)), chart[1:]
        )

    def test_room_endpoints_and_basis(self):
        w = square()
        self.assertEqual(room_precision(w, "ok")["room_cells"], 1)
        w.uv[:, 1] = 0.14 - w.uv[:, 1]
        with self.assertRaises(ValueError):
            room_precision(w, "inverted")
        w = square()
        w.uv[w.uv[:, 0] > 0.1, 0] = 0.2 - 1.0e-10
        with self.assertRaises(ValueError):
            room_precision(w, "rounded-across-boundary")

    def test_registration_separates_depth_from_lateral(self):
        a, b = square(), square(0.04)
        b.position[:, 0] += 0.13
        fit = room_registration(a, b)
        self.assertEqual(fit["unmatched"], 0)
        self.assertAlmostEqual(fit["max_offset_m"], 0.04)
        self.assertAlmostEqual(fit["max_in_plane_m"], 0.13)
        self.assertEqual(room_mapping(a, b)["outside_fraction"], 0.0)
        b.uv += 0.2
        self.assertEqual(room_registration(a, b)["unmatched"], 2)
        self.assertEqual(room_mapping(a, b)["relation"], "different")

    def test_one_sided_backing_cast(self):
        pane = square(0.4)
        pos, ray = points(pane, True)
        self.assertEqual(len(pos), 86)
        a, b = square(0.3), square()
        a.indices = a.indices.reshape(-1, 3)[:, ::-1].ravel()
        sides = Mesh(
            np.vstack((a.position, b.position)),
            np.r_[a.indices, b.indices + 4],
            np.vstack((a.normal, b.normal)),
            np.vstack((a.uv, b.uv)),
            np.r_[a.sizes, b.sizes],
            {},
        )
        first = trace(sides, pos, ray)
        self.assertTrue((first.hit & ~first.facing).all())
        right = front_support(sides, pos, ray, first)
        self.assertTrue((right.hit & right.facing).all())
        np.testing.assert_allclose(right.distance, 0.4)
        np.testing.assert_allclose(first.distance, 0.1)
        self.assertFalse(front_support(a, pos, ray, trace(a, pos, ray)).hit.any())


class MaterialChecks(unittest.TestCase):
    def test_shared_assets_are_relative_and_typed(self):
        names = {f"Campus/shared/X_{role}.png": role for role in ROLES}
        links = {f"A_{role}.png": f"../shared/X_{role}.png" for role in ROLES}

        def resolve(files, aliases):
            return bindings("Campus/A", "A", {"sharedAssets": aliases}, files, share_far=True)

        target = resolve(names, links)
        self.assertEqual(len(target), 15)
        self.assertEqual(target["A_LOD2_Normal.png"], "Campus/shared/X_Normal.png")
        for bad in (
            "../shared/X_MaskMap.png",
            "../shared/X_normal.png",
            "C:/X_Normal.png",
            "../../../shared/X_Normal.png",
            "/shared/X_Normal.png",
        ):
            with self.assertRaises(ValueError):
                resolve(names, {**links, "A_Normal.png": bad})
        with self.assertRaises(ValueError):
            resolve({**names, "Campus/A/A_Normal.png": "conflicting version"}, links)

    def test_snow_and_normal_alpha_survive(self):
        mask = np.array([[[120, 130, 90, 5], [0, 0, 0, 200], [100, 100, 0, 0]]], np.uint8)
        self.assertEqual(exclusive(mask), 2)
        self.assertEqual(mask.tolist(), [[[0, 130, 0, 5], [0, 0, 0, 200], [100, 0, 0, 0]]])
        pixels = np.array(
            [[[0, 0, 0, 30], [130, 125, 5, 40], [255, 255, 0, 56], [128, 128, 255, 0]]], np.uint8
        )
        image, stats = forward_normals(Image.fromarray(pixels))
        out = np.asarray(image)
        np.testing.assert_array_equal(out[..., 3], pixels[..., 3])
        np.testing.assert_array_equal(out[0, 0, :3], [128, 128, 255])
        np.testing.assert_array_equal(out[0, 1, :2], pixels[0, 1, :2])
        self.assertTrue((out[..., 2] >= 128).all())
        self.assertEqual(stats["black"], 1)
        with self.assertRaises(ValueError):
            forward_normals(Image.new("RGB", (1, 1)))

    def test_complete_campus_cannot_skip_recovery_pins(self):
        import json
        from unittest.mock import patch

        from pack import sha
        from scope import FOLDER, ORIGINALS

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            evidence = folder / "recovery.json"
            recovery = dict(commit=CAMPUS, unavailable=[], complete=True, missing={})
            evidence.write_text(json.dumps(recovery))
            files = {name: sha(name.encode()) for name in [*ORIGINALS, FOLDER + "settings.json"]}
            record = dict(commit=CAMPUS, expected=files, complete=True, pending=[])
            with self.assertRaisesRegex(ValueError, "Unexpected campus manifest"):
                select_inputs(folder, record, "Chicago")
            for name in files:
                write_once(folder / "reference" / name, name.encode())
            pin = sha(json.dumps(files, sort_keys=True, separators=(",", ":")).encode())
            with patch("scope.CHECKPOINT", pin):
                self.assertEqual(select_inputs(folder, record, "Chicago"), (files, {}))
                self.assertRaises(ValueError, select_inputs, folder, record, "Penn")
                evidence.write_text(json.dumps(dict(recovery, complete=False, missing={"a": {}})))
                with self.assertRaisesRegex(ValueError, "Refresh"):
                    select_inputs(folder, record, "Chicago")
                evidence.write_text(json.dumps(recovery))
                for name in files:
                    file = folder / "reference" / name
                    file.write_bytes(b"wrong file with correct name")
                    with self.assertRaisesRegex(ValueError, "Unverified prop"):
                        select_inputs(folder, record, "Chicago")
                    file.write_bytes(name.encode())

    def test_stale_recovery_does_not_open_scope(self):
        import json

        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "recovery.json"
            write_once(dest, json.dumps(dict(commit=CAMPUS, unavailable=[])).encode())
            before = dest.read_bytes()
            write_once(dest, before)
            with self.assertRaises(ValueError):
                write_once(dest, b"changed")
            self.assertEqual(dest.read_bytes(), before)
            fake = dict(commit=CAMPUS, expected={"another/file.fbx": "a" * 64}, complete=False, pending=[])
            for flag in [True, False]:
                with self.assertRaises(ValueError):
                    select_inputs(Path(tmp), fake, "Chicago", flag)


if __name__ == "__main__":
    unittest.main()
