"""Regression checks for worst-view comparisons and their on-disk masks."""

from io import BytesIO
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from assessment import silhouette
from contours import encode, validate, image_path, rows_for, SIZE
from pack import sha
import json


class ContourTests(unittest.TestCase):
    def test_masks_keep_screen_orientation_and_scope(self):
        a = np.zeros((SIZE, SIZE), dtype=bool)
        b = a.copy()
        a[0, :3] = True
        b[0, 1:4] = True
        raw, counts = encode(a, b)
        self.assertEqual(counts, [1, 1, 2])
        with Image.open(BytesIO(raw)) as image:
            self.assertEqual([image.getpixel((x, SIZE - 1)) for x in range(5)], [1, 3, 3, 2, 0])
            self.assertEqual(image.getpixel((1, 0)), 0)
        self.assertRaises(ValueError, encode, a[:-1], b)
        self.assertRaises(ValueError, encode, a.astype(float), b)

    def test_minimum_selected_after_a_tie(self):
        x = np.array([[True, True, False]])
        y = np.array([[True, False, True]])
        frames = [(315, 0, x, y), (0, 0, x, x), (45, 70, y, x)]
        selected = []
        with patch("assessment.projected_pairs", return_value=iter(frames)):
            stats = silhouette(None, None, capture=selected)
        self.assertEqual(stats["worst_azimuth"], 45)
        self.assertEqual(stats["worst_elevation"], 70)
        self.assertEqual(stats["min_iou"], round(1 / 3, 6))
        self.assertIs(selected[0], y)
        self.assertIs(selected[1], x)

    def test_counts_cameras_and_index_must_agree(self):
        s = dict(views=24, worst_azimuth=180, worst_elevation=35, min_iou=0.5, mean_iou=0.75)
        r = dict(
            scope="body", level="LOD1", stats=s, pixels=[1, 1, 2], image=image_path("A", "B", "LOD1", "body")
        )
        validate(r, "A", "B", "LOD1", "body", s)
        for change in (
            dict(scope="whole"),
            dict(level="LOD2"),
            dict(image="elsewhere"),
            dict(pixels=[1, 1, 3]),
            dict(pixels=[0, 0, 0]),
        ):
            self.assertRaises(ValueError, validate, dict(r, **change), "A", "B", "LOD1", "body", s)
        invalid = dict(s, worst_elevation=42)
        self.assertRaises(ValueError, validate, dict(r, stats=invalid), "A", "B", "LOD1", "body", invalid)
        source = b"test"
        data = json.dumps({"B": {}}).encode()
        report = dict(project="A", build=sha(source), assessment=sha(data), models={"B": [r]})
        for build in (source, b"stale"):
            with self.assertRaises(ValueError):
                list(rows_for(report, "A", build, data, [dict(p="A", asset="B")]))
