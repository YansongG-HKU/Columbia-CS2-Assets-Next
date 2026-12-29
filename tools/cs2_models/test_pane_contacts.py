"""Analytic triangle-section fixtures. Touching a frame must not count as penetration."""

from types import SimpleNamespace
import unittest

import numpy as np

from pane_contacts import cuts, row, summary


def surface(xyz):
    return SimpleNamespace(
        position=xyz.reshape(-1, 3), indices=np.arange(xyz.size // 3), sizes=np.full(len(xyz), 3)
    )


class Crossings(unittest.TestCase):
    def setUp(self):
        self.a = np.array([[[-2.0, -1, 0], [2, -1, 0], [0, 1, 0]]])
        self.b = np.array([[[0, -2.0, -1], [0, 2, -1], [0, 0, 1]]])

    def test_interior_span_is_symmetric(self):
        for a, b in [(self.a, self.b), (self.b, self.a), (self.a[:, ::-1], self.b[:, ::-1])]:
            keep, d, depth, pt = cuts(a, b)
            np.testing.assert_array_equal(keep, [0])
            np.testing.assert_allclose(d, [2])
            np.testing.assert_allclose(depth, [1])
            np.testing.assert_allclose(np.sort(pt[0], axis=0), [[0, -1, 0], [0, 1, 0]])
        abc = self.b.copy()
        abc[0, 1] = [0, 0.24, 0]
        self.assertAlmostEqual(cuts(self.a, abc)[1][0], 1.24)

    def test_contacts_and_thresholds(self):
        for trial in [
            self.a,
            self.b + [0, 0, 1],
            self.b + [0, 0, 0.999],
            self.b + [0, 3.0, 0],
            self.b + [0, 1.999, 0],
            self.b + [2, 0, 0],
        ]:
            self.assertEqual(len(cuts(self.a, trial)[0]), 0)
        self.assertEqual(len(cuts(self.a, self.b + [0, 1.9989, 0])[0]), 1)

    def test_rotated_translated_and_batch(self):
        a, b = self.a, self.b
        q, _ = np.linalg.qr(np.random.default_rng(22).normal(size=(3, 3)))
        offset = [16.0, -218.0, 97.0]
        left = np.repeat(a, 3, axis=0) @ q + offset
        right = np.concatenate([b + [0, 4, 0], b, b + [0, -0.25, 0]]) @ q + offset
        k, d, _, _ = cuts(left, right)
        np.testing.assert_array_equal(k, [1, 2])
        np.testing.assert_allclose(d, [2, 1.75])

    def test_random_pairs_against_line_clipped_by_six_half_planes(self):
        # Independent reference. Solve the planes explicitly, then bound the line
        # parameter using the inward normal to each edge in its own triangle.
        left, right = np.random.default_rng(913).normal(size=(2, 512, 3, 3))
        expect = {}
        for index, (a, b) in enumerate(zip(left, right, strict=True)):

            def perpendicular(t):
                n = np.cross(t[1] - t[0], t[2] - t[0])
                return n / np.linalg.norm(n)

            x, y = perpendicular(a), perpendicular(b)
            da, db = (a - b[0]) @ y, (b - a[0]) @ x
            if min(da.max(), -da.min(), db.max(), -db.min()) <= 0.001:
                continue
            v = np.cross(x, y)
            v /= np.linalg.norm(v)
            at = np.linalg.solve(np.stack([x, y, v]), [a[0] @ x, b[0] @ y, 0])
            lo, hi = -np.inf, np.inf
            for triangle, n in [(a, x), (b, y)]:
                for u, w in zip(triangle, np.roll(triangle, -1, axis=0), strict=True):
                    toward = np.cross(n, w - u)
                    slope = toward @ v
                    edge = (u - at) @ toward / slope
                    if slope > 0:
                        lo = max(lo, edge)
                    else:
                        hi = min(hi, edge)
            if hi - lo > 0.001:
                expect[index] = (hi - lo, at + lo * v, at + hi * v)
        self.assertGreater(len(expect), 50)
        rows, d, _, points = cuts(left, right)
        self.assertEqual(list(rows), list(expect))
        for i, length, ends in zip(rows, d, points, strict=True):
            size, start, finish = expect[i]
            self.assertAlmostEqual(length, size, places=8)
            np.testing.assert_allclose(ends, [start, finish], atol=1e-9)

    def test_descriptor_and_face_order(self):
        stats = summary(surface(np.concatenate([self.a + [3, 0, 0], self.a])), surface(self.b))
        self.assertEqual(stats["count"], 1)
        self.assertEqual(stats["lines"][0][:3], [1, 0, 2])
        body = dict(name="Hall", sha256="old", triangles=2)
        win = dict(name="Hall_Win", sha256="new", triangles=1)
        cells = row("Next", body, win, stats)
        self.assertEqual(cells[4:14], [1, 1, 1, 2, 2, 1, 0, 0, 0, 0])
        stats["lines"][0][1] = 1
        with self.assertRaises(ValueError):
            row("Next", body, win, stats)
        distant = summary(surface(self.a), surface(self.b + [0, 4.0, 0]))
        self.assertEqual(row("Next", body, win, distant)[8:14], [""] * 6)


if __name__ == "__main__":
    unittest.main()
