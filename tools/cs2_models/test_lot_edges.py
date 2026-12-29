"""Height and range limits must come from clipped triangles and all distance tiers."""

import unittest

import numpy as np

from lot_edges import clip, envelope, export, FIELDS


class LotTests(unittest.TestCase):
    def test_clipped_height_is_not_an_unclipped_ground_vertex(self):
        t = np.array([[[3.0, 0, -3], [5, 2, -1], [5, 4, 2]]])
        r = clip(t, 0, 1, 4)
        self.assertEqual(r, dict(low=1.001, high=4.0, maximum=1.0, spans=[[-1.999, 2.0]]))
        self.assertEqual(r, clip(t * [-1, 1, 1], 0, -1, 4))
        self.assertEqual(r, clip(t[:, :, ::-1], 2, 1, 4))
        self.assertIsNone(clip(t, 0, 1, 4.9991))

    def test_disconnected_endpoints_do_not_fill_gap(self):
        t = np.array([[[3.0, 0, -3], [5, 2, -1], [5, 4, 2]]])
        r = clip(np.concatenate([t, t, t + [0, 1, 7]]), 0, 1, 4)
        self.assertEqual(r["spans"], [[-1.999, 2.0], [5.001, 9.0]])
        self.assertEqual(r["high"], 5.0)
        self.assertIsNone(clip(t, 0, -1, 4))

    def test_minimum_lot_tracks_an_offset_distant_tier(self):
        def layer(a, b):
            return dict(after=dict(min_m=[a, 0.0, -12.0], max_m=[b, 30.0, 12.0]))

        m = dict(meshes={"Hall": layer(-32.0, 32.0), "Hall_LOD2": layer(-31.0, 32.35)})
        q = envelope(m)
        self.assertEqual((q["centered"], q["shifted"], q["center"]), ([9, 3], [9, 3], [0.175, 0.0]))
        record = dict(
            tier="LOD2",
            mesh="Hall_LOD2",
            sha256="d" * 64,
            side="X_max",
            edge=32,
            maximum=0.35,
            low=0.0,
            high=24.0,
            spans=[[-1.0, 3.0], [5.0, 8.0]],
        )
        result = list(
            export([dict(kind="building", p="Columbia", asset="Hall", plot=dict(edges=[record], allTiers=q))])
        )
        self.assertEqual(result[0], FIELDS)
        self.assertEqual(len(result), 3)
        self.assertEqual(result[2][-6:], ["Z", 5.0, 8.0, 9, 3, "untested"])
        self.assertTrue(all(len(row) == len(FIELDS) for row in result))


if __name__ == "__main__":
    unittest.main()
