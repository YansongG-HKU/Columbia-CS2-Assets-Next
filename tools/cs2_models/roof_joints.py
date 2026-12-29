"""Measured roof joints for far-distance models with a fixed triangle budget."""

import numpy as np
import shapely
from pack import require
from surface_split import Partition, layer_weights
from surfaces import normal


LOW = "NA_ColumbiaLowLibrary_13x10_LOD2"
LOW_SHA = "8d07cdc0a756f9f136efc6d3878f3f41ea7f5e365e6307199b5215a2180ba53f"


def low_library(body):
    """Re-tile four coplanar roof rectangles, retaining all dome spokes.

    The wings meet along the centreline. North and south roof charts stop
    at the transom. This also closes the original internal 20 x 10 mm pinhole
    under the octagonal drum, 9.2 metres below the start of the dome.
    """
    require(body.digest == LOW_SHA and len(body.tri) == 500, "Unexpected library roof")
    ids = np.array([[12, 212], [16, 216], [20, 220], [24, 224]])
    face = body.world[ids]
    require(
        np.max(abs(face[:, :, :, 1] - 23.7)) < 0.0001 and (body.normal[ids, 1] > 0.999999).all(),
        "Low Library roof height or winding",
    )
    charts = face[:, :, :, [0, 2]]
    plates = shapely.union_all(shapely.polygons(charts), axis=1)
    limits = shapely.bounds(plates)
    require(
        np.allclose(
            limits,
            [[-15, -38.25, 15, -9], [0.01, -24, 29.25, 6], [-29.25, -24, -0.01, 6], [-17, -8.99, 17, 16]],
            atol=0.0001,
            rtol=0,
        ),
        "Unexpected roof dimensions",
    )
    require(
        np.all(np.abs(shapely.area(plates) - shapely.area(shapely.envelope(plates))) < 1.0e-8),
        "Roof is not rectangular",
    )
    new = limits.copy()
    new[0, 3] = limits[1, 1]
    new[1, 0] = new[2, 2] = 0.0
    new[3, 1] = limits[1, 3]
    previous = shapely.union_all(plates)
    expected = shapely.box(*new.T)
    joined = shapely.union_all(expected)
    seam = shapely.difference(joined, previous)
    require(
        shapely.difference(previous, joined).area < 1.0e-9
        and abs(joined.area - shapely.area(expected).sum()) < 1.0e-8
        and abs(seam.area - 0.0002) < 1.0e-7
        and shapely.covers(shapely.box(-0.011, -9.001, 0.011, -8.989), seam),
        "Unreviewed gap or duplicate roof",
    )
    edits = []
    for k, rows in enumerate(ids):
        xy = charts[k]
        first, last = limits[k], new[k]
        uvw = (xy - first[:2]) / (first[2:] - first[:2])
        moved = last[:2] + uvw * (last[2:] - last[:2])
        weights = np.stack([layer_weights(points, out) for points, out in zip(xy, moved)])
        vertices = weights @ body.local[body.tri[rows]]
        attrs = {kind: data[rows].copy() for kind, data in body.charts.items()}
        if k in (0, 3):
            # Clip the long charts. Preserve the two wing charts with a 10 mm
            # increase over 29.24 m rather than stretching beyond their atlas.
            for kind, data in attrs.items():
                values = weights @ data
                attrs[kind] = normal(values) if kind in ("Normal", "Tangent", "Binormal") else values
        edits.append(Partition(rows, np.array([], dtype=int), vertices, attrs, 0.0, 0.0, 0.0))
    old_pairwise = sum(q.area for q in plates) - previous.area
    edits[0].removed = float(old_pairwise)
    return edits, dict(
        sealed_below_drum_m2=float(seam.area),
        retiled_roofs=4,
        dome_changed=False,
        maximum_wing_scale_change=float((limits[1, 0] - new[1, 0]) / (limits[1, 2] - limits[1, 0])),
    )


LEWISOHN = "NA_LewisohnHall_6x4_LOD2"
LEWISOHN_SHA = "03529a155a313824b96b39ae49fc2af17c9875498b0a629b259ab90ddb6f189b"


def lewisohn(body):
    """End the top stair at the landing edge, preserving its six triangles and charts."""
    require(body.digest == LEWISOHN_SHA and len(body.tri) == 500, "Unexpected Lewisohn steps")
    top = np.arange(207, 211)
    boundary = body.local[top]
    edge = body.local[[17, 21]]
    require(
        np.array_equal(edge[:, 1:], np.tile(edge[0, 1:], (2, 1)))
        and (boundary[:, 1] == edge[0, 1]).all()
        and edge[0, 2] == 10.0
        and np.allclose(boundary[:, 0], [1.78, 1.5, -1.5, -1.78], atol=0.00001)
        and np.ptp(boundary[:, 2]) == 0,
        "Stair dimensions changed",
    )
    gap = float(edge[0, 2] - boundary[0, 2])
    require(0.00039 < gap < 0.00041, "Unexpected tread overlap")
    # Shift all corners sharing these points, including the two adjoining
    # risers. Do not detach a top seam, stretch the riser base or alter UVs.
    mask = np.isin(body.tri, top)
    rows = np.flatnonzero(mask.any(1))
    require(
        np.array_equal(rows, [299, 301, 302, 303, 304, 305, 306, 307, 308])
        and not np.ptp(body.smoothing[rows]),
        "Unexpected adjacent faces",
    )
    tri = body.local[body.tri[rows]].copy()
    tri[:, :, 2][mask[rows]] = edge[0, 2]
    level = body.normal[rows, 1] > 0.9999999
    require(level.sum() == 6, "Top landing winding")

    def region(t):
        return shapely.union_all(shapely.polygons(t[:, :, [0, 2]]))

    landing = region(body.local[body.tri[[13, 35]]])
    before = region(body.local[body.tri[rows[level]]])
    after = region(tri[level])
    require(
        after.intersection(landing).area == 0
        and after.union(landing).equals(before.union(landing))
        and after.intersection(landing).length > 3.55,
        "Landing seam",
    )
    loss = 0.0
    # Compare each riser as one face. A moved internal diagonal changes
    # two triangles but does not add or remove any surface.
    for sign in (-1, 1):
        side = body.normal[rows, 0] * sign > 0.9999999
        a = shapely.union_all(shapely.polygons(tri[side, :, 1:]))
        b = shapely.union_all(shapely.polygons(body.local[body.tri[rows[side]]][:, :, 1:]))
        loss += a.symmetric_difference(b).area
    require(loss < 0.00007, "Riser change")
    corners = {k: v[rows].copy() for k, v in body.charts.items()}
    piece = Partition(
        rows, np.array([35]), tri, corners, float(landing.intersection(before).area), float(loss), 0.0
    )
    return [piece], dict(tread_end_trim_m=gap, tread_uv_changed=False)
