"""Regressions for reviewed relief recipes, group placement and residuals."""

from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import json

import numpy as np
from assemblies import offset, turn
from assembly_offsets import COLUMNS
from cloister import screen_count
from far_details import revise
from orbit_groups import layout, aggregate
from pack import sha


class ReliefTests(unittest.TestCase):
    def test_different_mesh_or_derived_map_stops_before_edit(self):
        item = "CobbGate"
        stem = item + "_LOD2"
        meta = dict(asset=item, textures={stem + "_BaseColor.png": dict(output_sha256="0" * 64)}, meshes={})
        streams = {item: b"main", stem: b"far"}
        prior = deepcopy(streams)
        with self.assertRaisesRegex(ValueError, "Unexpected far atlas"):
            revise(streams, meta)
        expected = sha(json.dumps({k: v["output_sha256"] for k, v in meta["textures"].items()}).encode())
        with patch("far_details.PINS", {item: dict(main=sha(b"old"), maps=expected)}):
            meta["meshes"][stem] = {}
            with self.assertRaisesRegex(ValueError, "Stale geometry"):
                revise(streams, meta)
        self.assertEqual(prior, streams)
        revise(streams, dict(asset="Other"))
        self.assertEqual(prior, streams)

    def test_tracery_must_leave_through_bay_open(self):
        pixels = np.full((1024, 1024), 255, np.uint8)
        mesh = SimpleNamespace(uv=np.array([[0.5, 0.7]]))
        self.assertEqual(screen_count(mesh, pixels), {})
        mesh.uv[0, 0] = 0.96
        with self.assertRaisesRegex(ValueError, "Missing tracery"):
            screen_count(mesh, pixels)
        tile = pixels.T[875:1015, 8:848]
        tile.fill(0)
        tile[:, :75] = 255
        tile[:36, 75] = 255
        self.assertEqual(screen_count(mesh, pixels), {"tracery": 4})
        tile[90, 420] = 255
        tile[0, 0] = 0
        with self.assertRaisesRegex(ValueError, "passage"):
            screen_count(mesh, pixels)


class AssemblyTests(unittest.TestCase):
    def setUp(self):
        self.anchor = dict(asset="Bridge", offset_m=[0, 0, 0], quarter_turns=0)
        self.lamp = dict(
            asset="Lamp",
            id="Lamp#1",
            offset_m=[8, 3, 7],
            quarter_turns=1,
            level_offsets={"Main": [8, 3, 7], "_LOD1": [8, 3.001, 7], "_LOD2": [8, 3.000000477, 7]},
        )

    def test_tier_offsets_do_not_silently_use_main(self):
        self.assertEqual(offset(self.lamp, "_LOD2").tolist(), [8, 3.000000477, 7])
        self.assertEqual(offset(self.lamp, "_LOD1").tolist(), [8, 3.001, 7])
        self.assertEqual(offset(self.anchor, "_LOD1").tolist(), [0, 0, 0])
        self.assertEqual(([1, 0, 0] @ turn(1) + offset(self.lamp, "")).tolist(), [8, 3, 6])
        with self.assertRaises(ValueError):
            offset(self.lamp, "LOD1")
        del self.lamp["level_offsets"]["_LOD1"]
        with self.assertRaises(ValueError):
            offset(self.lamp, "_LOD2")
        with self.assertRaises(ValueError):
            offset(dict(offset_m=[0, np.nan, 1]), "")

    def test_count_instances_and_reject_ambiguous_names(self):
        obj = {"groups": {"test": {"instances": [self.anchor, self.lamp, dict(self.lamp, id="Lamp#2")]}}}
        v = layout(obj, "test")
        self.assertEqual(len(v["members"]), 3)
        self.assertEqual(v["members"][-1]["positions"][-1][1], 3.000000477)
        values = {
            k: dict(hidden=[], local=[], meshes=[dict(kind="Body", triangles=n)])
            for k, n in [("Lamp", 7), ("Bridge", 100)]
        }
        self.assertEqual(aggregate(v["members"], values)["meshes"], [dict(kind="Body", triangles=114)])
        obj["groups"]["test"]["instances"][2]["id"] = "Lamp#1"
        with self.assertRaises(ValueError):
            layout(obj, "test")

    def test_historical_vertex_in_scene_coordinates(self):
        pt = dict.fromkeys(COLUMNS, 0)
        pt.update(
            group="Assembly",
            asset="Hall",
            scene_sha256="c",
            scene_x_m=-3,
            local_x_m=10,
            original_gap_m=0.0325627,
            candidate_gap_m=0.03256269,
            vertex_index_0_based=49,
        )
        g = {
            "sha256": "c",
            "members": {
                "Hall": dict(offset_m=[0, 0, 0], quarter_turns=0, points=19, surface_matched=18),
                "Court": dict(offset_m=[0, 0, 0], quarter_turns=0, points=9, surface_matched=9),
            },
        }
        doc = dict(groups={"Assembly": g}, residuals=[[pt[c] for c in COLUMNS]])
        mark = layout(doc, "Assembly")["marks"][0]
        self.assertEqual(mark, dict(model="Hall", index=49, mm=32.563, original=32.563, point=[-3, 0, 0]))
        doc["residuals"].clear()
        with self.assertRaisesRegex(ValueError, "residuals"):
            layout(doc, "Assembly")


if __name__ == "__main__":
    unittest.main()
