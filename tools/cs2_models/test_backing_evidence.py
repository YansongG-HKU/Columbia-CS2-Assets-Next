"""A change in first-hit order can only pass with two matching faces on each mesh."""

import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from backing_evidence import validate
from retopology import backing
from support import Trace


def planes(reverse_first=False, shift=0.0, only_one=False):
    a = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]])
    b = a[::-1].copy()
    b[:, 2] += shift
    xyz = [b, a] if reverse_first else [a, b]
    p = np.vstack(xyz[:1] if only_one else xyz)
    return SimpleNamespace(position=p, indices=np.arange(len(p)), sizes=np.full(len(p) // 3, 3))


class PairTests(unittest.TestCase):
    def compare(self, original, changed):
        def ray(initial):
            return Trace(np.array([0]), np.array([1.0]), np.array([initial]))

        with (
            patch(
                "retopology.points", return_value=(np.array([[0.0, 0.0, 1.0]]), np.array([[0.0, 0.0, -1.0]]))
            ),
            patch("retopology.trace", side_effect=[ray(True), ray(False)]),
        ):
            return backing(original, changed, [object()])

    def test_resolve_ties_only_when_both_geometries_have_both_sides(self):
        proof = self.compare(planes(), planes(True))
        self.assertEqual(validate(proof, 1), 1)
        self.assertEqual(proof["before"]["backfaces"], 0)
        self.assertEqual(proof["after"]["backfaces"], 1)
        self.assertEqual(proof["after"]["coincident"][0]["front"], 1)
        for mesh in [
            planes(True, only_one=True),
            planes(True, shift=0.000002),
            planes(True, shift=0.000000001),
            planes(True, shift=0.001),
        ]:
            with self.assertRaises(ValueError):
                self.compare(planes(), mesh)
        with self.assertRaises(ValueError):
            self.compare(planes(only_one=True), planes(True))

    def test_delivery_preserves_equal_depth_witnesses(self):
        from backing_evidence import collect, verify_events

        proof = self.compare(planes(), planes(True))
        body = dict(base="a" * 64, verified="b" * 64, holdout=dict(support=proof))
        payload = {"files": {"k/A.fbx": {"sha256": "b" * 64}, "k/A_Win.fbx": {"sha256": "c" * 64}}}
        events = collect(dict(bodies={"A": body}))
        verify_events(events, payload)
        payload["files"]["k/A.fbx"]["sha256"] = "d" * 64
        with self.assertRaises(ValueError):
            verify_events(events, payload)

    def test_reject_summary_or_distance_tampering(self):
        proof = self.compare(planes(), planes(True))
        for updates in (
            dict(first_front=True),
            dict(probe=1),
            dict(back_m=1 + 1e-9),
            dict(front=0),
            dict(front_m=-1),
            dict(front_m=float("nan")),
        ):
            edited = deepcopy(proof)
            edited["after"]["coincident"][0].update(updates)
            with self.assertRaises(ValueError):
                validate(edited, 1)
        for rows in ([], proof["after"]["coincident"] * 2):
            edited = deepcopy(proof)
            edited["after"]["coincident"] = rows
            with self.assertRaises(ValueError):
                validate(edited, 1)
        edited = deepcopy(proof)
        edited["after"]["backfaces"] = 0
        with self.assertRaises(ValueError):
            validate(edited, 1)


if __name__ == "__main__":
    unittest.main()
