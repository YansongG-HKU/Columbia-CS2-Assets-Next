"""Offline manufactured tests for placement-dependent surface repairs and shipping."""

from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from zipfile import ZipFile

import numpy as np

from assembly_contacts import buffers, cross, views
from assembly_finish import guarded_cover
from assembly_option import changes, check_ready, collect, read_changes, ready_zip
from depth_check import sample
from glass_join import retriangulate
from pack import sha
from sheet_uv import profile


class ContactTests(unittest.TestCase):
    def test_layer_indices_and_different_texture_sizes(self):
        def make(z):
            return SimpleNamespace(
                position=np.array([[0.0, 0.0, z], [4.0, 0.0, z], [0.0, 4.0, z]]),
                indices=np.arange(3),
                normal=np.array([[0.0, 0.0, 1.0]] * 3),
                uv=np.tile([0.63, 0.63], (3, 1)),
            )

        scene = {"one": make(1.0), "off": make(9.0), "other": make(1.0)}
        pairs = list(cross(scene))
        self.assertEqual([(a, b) for a, b, _ in pairs], [("one", "other")])
        xyz, t, n, uv, mask, plans = buffers(scene, pairs)
        ids = plans[0][3]
        self.assertEqual(ids.tolist(), [[0, 2]])
        self.assertEqual(t[2].tolist(), [6, 7, 8])
        self.assertTrue(mask.all())
        rgb = np.full((2, 2, 3), 255, np.uint8)
        second = np.full((8, 8, 3), 255, np.uint8)
        second[2, 5, 0] = 243
        depth = np.ones((5, 5))
        r = sample(xyz, t, uv, n, rgb, depth, ids, 0.00025, second)
        self.assertEqual(r[1].tolist(), [3])
        self.assertEqual(r[3].tolist(), [12])
        self.assertFalse(sample(xyz, t, uv, n, rgb, depth, ids, 0.00025)[1].any())
        self.assertFalse(sample(xyz, t, uv, n, rgb, depth + 1, ids, 0.00025, second)[1].any())
        self.assertEqual(sum(len(v) for _, v in views()), 225)
        self.assertEqual(sum(len(v) for _, v in views(True)), 298)

    def test_alpha_margin_cover(self):
        mask = np.full((32, 32), 255, np.uint8)
        t = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        uv = t[:, :2] * 0.25 + 0.25
        self.assertEqual(guarded_cover(t, mask, uv, t), [4, 4, 20, 20])
        mask[4, 4] = 254
        self.assertRaises(ValueError, guarded_cover, t, mask, uv, t)
        self.assertRaises(ValueError, guarded_cover, t, mask, uv, t + np.array([2.0, 0.0, 0.0]))
        self.assertRaises(ValueError, guarded_cover, t, mask, t[:, :2], t)

    def test_cap_retriangulation_keeps_vertex_set_and_winding(self):
        # L-shaped lower end of a 28 m curtain wall with a near-collinear fan.
        pos = np.array(
            [[0.0, 0.0, 0.0], [28.0, 0.0, 0.0], [28.0, 0.018, 0.0], [27.982, 0.018, 0.0], [0.0, 0.018, 0.0]]
        )
        face = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4]])
        new, count = retriangulate(pos, face)
        self.assertEqual(count, 3)
        self.assertEqual(np.unique(new).tolist(), list(range(5)))
        parts = pos[new]
        area = np.cross(parts[:, 1] - parts[:, 0], parts[:, 2] - parts[:, 0])[:, 2]
        self.assertTrue((area > 0).all())
        self.assertAlmostEqual(area.sum() / 2, 0.504)
        self.assertEqual(profile(parts, parts[:, :, :2])["max_stretch"], 1)
        self.assertGreater(
            (area / np.linalg.norm(np.roll(parts, 1, axis=1) - parts, axis=-1).max(1)).min(), 0.01
        )


class AssemblyDownloadTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.config = "b/Hall/settings.json"
        self.base = "b/Hall/Hall.fbx"
        self.tex = "b/Peer/Peer_Normal.png"
        self.data = {
            self.base: b"untrimmed",
            "b/Hall/Hall_LOD1.fbx": b"level1",
            "b/Hall/Hall_LOD2.fbx": b"level2",
            self.tex: b"shared",
            self.config: json.dumps(
                dict(sharedAssets={"Hall_Normal.png": "../Peer/Peer_Normal.png"})
            ).encode(),
        }
        for k, v in self.data.items():
            f = self.home / k
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(v)
        self.doc = dict(
            project="Chicago",
            revision="a" * 40,
            editor="untested",
            files={k: dict(sha256=sha(v), size=len(v)) for k, v in self.data.items()},
        )
        row = dict(
            path=self.base,
            stem="Hall",
            asset="Hall",
            before=sha(b"untrimmed"),
            after=sha(b"combined"),
            size=8,
        )
        self.placement = dict(Hall=dict(directory="b/Hall"))
        layer = dict(before=dict(conflict=0), edits={})
        main = dict(before=dict(conflict=1), after=dict(conflict=0), edits=dict(Hall=row))
        cfg = dict(
            placement=self.placement,
            required=sorted(self.data),
            layers=dict(Main=main, _LOD1=layer, _LOD2=layer),
        )
        self.book = dict(project="Chicago", revision="a" * 40, editor="untested", groups={"Court": cfg})

    def archive(self, extra=None):
        file = BytesIO()
        with ZipFile(file, "w") as z:
            z.writestr("Court/" + self.base, b"combined")
            if extra:
                z.writestr(extra, b"extra")
        return file.getvalue()

    def test_complete_group_and_unchanged_standalone(self):
        self.assertEqual(collect(self.placement, self.doc, self.home), set(self.data))
        data = ready_zip(self.doc, self.book, self.archive(), self.home)
        self.assertEqual(check_ready(self.doc, self.book, data), 5)
        with ZipFile(BytesIO(data)) as z:
            self.assertEqual(z.read("Court/" + self.tex), b"shared")
            self.assertEqual(z.read("Court/" + self.base), b"combined")
        self.assertEqual((self.home / self.base).read_bytes(), b"untrimmed")

    def test_mixed_release_and_invalid_member(self):
        known = changes(self.book, self.doc)
        for name in ("Court/Extra.fbx", "../external.fbx", "Court/b/hall/hall.fbx"):
            self.assertRaises(ValueError, read_changes, self.archive(name), known)
        self.doc["files"][self.base]["sha256"] = "a" * 64
        self.assertRaises(ValueError, changes, self.book, self.doc)

    def test_missing_or_unsafe_map(self):
        self.doc["files"].pop(self.tex)
        self.assertRaises(ValueError, collect, self.placement, self.doc, self.home)
        (self.home / self.config).write_text(
            json.dumps(dict(sharedAssets={"Hall_Normal.png": "../../../external.png"}))
        )
        self.assertRaises(ValueError, collect, self.placement, self.doc, self.home)
