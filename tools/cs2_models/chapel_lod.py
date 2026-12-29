"""Hand-authored distant St Paul's Chapel, for two exact source revisions only.

Keep 366 source faces, including the drum, dome and all window-bearing walls.
Replace thin bands of moulding, columns, the finial and the roundel with 134
triangles. The face list stores zero-based half-open ranges. Each material sample
comes from the corresponding feature of that particular revision.
"""

from pathlib import Path
import numpy as np
from retopology import replace, verify
from pack import require, parse


def assemble(geo, mesh, source_id):
    recipe = parse(Path(__file__).with_name("chapel-faces.json").read_bytes())
    require(source_id in recipe, "Unreviewed chapel revision")
    plan = recipe[source_id]
    keep = np.zeros(len(mesh.sizes), bool)
    for start, stop in plan["kept"]:
        keep[start:stop] = True
    require(len(keep) == 1604 and keep.sum() == 366, "Chapel component list drift")
    positions = mesh.position[mesh.indices.reshape(-1, 3)]
    charts = mesh.uv.reshape(-1, 3, 2)
    extra = []
    uv = []

    def strip(low, high, samples):
        require(len(low) == len(high) == len(samples), "Panel ring mismatch")
        for i, sample in enumerate(samples):
            j = (i + 1) % len(samples)
            extra.extend(([low[i], high[i], high[j]], [low[i], high[j], low[j]]))
            uv.extend((charts[sample], charts[sample]))

    def ring(x, z, angles, radius, y):
        return np.column_stack(
            (x + np.cos(angles) * radius, np.full(len(angles), y), z + np.sin(angles) * radius)
        )

    # Alternate stone piers with brick reveals. The collar overlaps both roofs.
    az = np.deg2rad(np.repeat(np.arange(0, 360, 45), 2) + np.tile([-8.0, 8.0], 8))
    collar = ring(0, 0.95, az, 1.88, 28.874)
    strip(ring(0, 0.95, az, 2.0, 28.4), collar, [plan["stone"]] * 16)
    strip(collar, ring(0, 0.95, az, 1.88, 31.435), [plan["pier"], plan["brick"]] * 8)

    def end_ring(y):
        p = positions[plan["spire"]].reshape(-1, 3)
        vertices = np.unique(p[np.abs(p[:, 1] - y) < 0.001], axis=0)
        # Move the angular seam off the -X vertices of the hexagon.
        angle = np.arctan2(vertices[:, 2] - 0.95, vertices[:, 0])
        return vertices[np.argsort((angle + 0.15) % (2 * np.pi))]

    strip(end_ring(32.93), end_ring(35.3), plan["finial"])
    for x in (-5.4, -1.8, 1.8, 5.4):
        az = np.deg2rad(np.arange(18, 360, 72))
        strip(ring(x, 21.06, az, 0.47, 0.32), ring(x, 21.06, az, 0.3478, 9.39), [plan["post"]] * 5)

    def border(y):
        return [[8.91, y, 21.73], [-8.91, y, 21.73], [-8.91, y, 21.27], [8.91, y, 21.27]]

    strip(border(10.99), border(11.71), [plan["frieze"]] * 4)
    # Keep the original affine UV mapping of the decorative medallion.
    old = positions[plan["medallion"]].reshape(-1, 3)
    tuv = charts[plan["medallion"]].reshape(-1, 2)
    a = np.column_stack((old[:, :2], np.ones(len(old))))
    transform = np.linalg.lstsq(a, tuv, rcond=None)[0]
    require(np.abs(a @ transform - tuv).max() < 1e-6, "Roundel chart mismatch")
    angle = np.arange(12) * np.pi / 6
    ring_xy = np.column_stack([1.60 * np.cos(angle), 15.33 + 1.60 * np.sin(angle), np.full(12, 16.36)])
    for i in range(1, len(angle) - 1):
        panel = ring_xy[[0, i, i + 1]]
        extra.append(panel)
        uv.append(np.column_stack((panel[:, :2], np.ones(3))) @ transform)
    require(len(extra) == 134, "Unexpected chapel additions")
    replace(geo, mesh, keep, extra, uv)
    return keep


def build(doc, mesh, source_id, windows, stem):
    require(len(windows) == 1, "Chapel panes missing")
    keep = assemble(doc.one("Objects").one("Geometry"), mesh, source_id)
    angles = [(a, h) for h in (0, 8, 17, 42, 50, 70, 80, 90) for a in np.arange(0, 360, 7.5)]
    candidate, result = verify(doc, mesh, windows, stem, keep, angles)
    require(len(candidate.sizes) == 500, "Chapel retopology")
    return dict(original_faces=int(keep.sum()), new_faces=134, **result)
