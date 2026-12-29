"""Keep a two-triangle far wall when an adjacent triangle covers its entire narrow end strip.

New diagonal intersections would otherwise require a third triangle on these panels.
The positions follow measured intersections. Do not weld or interpolate between UV islands.
"""

from collections import Counter

import numpy as np
import shapely

from depth_check import SEPARATION
from surface_split import Partition, check, layer_weights, signed, stable_fragments


def trim(body, parents, above):
    parents = np.asarray(parents, dtype=int)
    above = np.asarray(above, dtype=int)
    check(
        parents.shape == (2,)
        and above.shape == (1,)
        and len(set([*parents, *above])) == 3
        and min(*parents, *above) >= 0
        and max(*parents, *above) < len(body.tri),
        "Expected two faces and a distinct cover",
    )
    tri = body.tri[parents]
    corners = np.unique(tri)
    check(len(corners) == 4 and not np.ptp(body.smoothing[parents]), "Expected a single quad")
    world = body.world[parents]
    n = body.normal[parents[0]]
    check((body.normal[np.r_[parents, above]] @ n > 1 - 1.0e-10).all(), "Cover orientation")
    check(np.max(np.abs((world - world[0, 0]) @ n)) <= 1.0e-8, "Warped wall")
    gap = np.max(np.abs((body.world[above[0]] - world[0, 0]) @ n))
    check(gap <= SEPARATION, "Separated end strip")
    axes = np.delete(np.arange(3), np.abs(n).argmax())
    xy = world[:, :, axes]
    cover = shapely.Polygon(body.world[above[0]][:, axes])
    panel = shapely.union_all(shapely.polygons(xy))
    check(
        isinstance(panel, shapely.Polygon)
        and panel.is_valid
        and abs(panel.area - np.abs(signed(xy)).sum() / 2) < 1.0e-8
        and panel.convex_hull.area - panel.area < 1.0e-9,
        "Non-convex or folded wall",
    )
    flat = {i: v for i, v in zip(tri.ravel(), xy.reshape(-1, 2), strict=True)}
    edges = Counter(tuple(sorted((t[j - 1], t[j]))) for t in tri for j in range(3))
    affected = {int(i) for i in corners if cover.covers(shapely.Point(flat[i]))}
    check(len(affected) == 2 and edges[tuple(sorted(affected))] == 1, "Not an outer edge")
    points = body.local[tri].copy()
    adjusted = world.copy()
    motion = []
    for i in sorted(affected):
        opposite = [k for k in sorted(set(corners) - affected) if edges[tuple(sorted((i, k)))] == 1]
        check(len(opposite) == 1, "Ambiguous edge")
        k = opposite[0]
        line = shapely.LineString([flat[i], flat[k]])
        segment = shapely.intersection(line, cover)
        check(
            isinstance(segment, shapely.LineString)
            and not segment.is_empty
            and segment.distance(shapely.Point(flat[i])) < 1.0e-10,
            "Disjoint cover",
        )
        u = segment.length / line.length
        check(0 < u < 0.001, "Wide edge resection")
        points[tri == i] = body.local[i] + u * (body.local[k] - body.local[i])
        original = world[tri == i][0]
        step = u * (world[tri == k][0] - original)
        motion.append(np.linalg.norm(step))
        adjusted[tri == i] = original + step
    check(max(motion) <= 0.001 and stable_fragments(points, adjusted).all(), "Edge displacement")
    projected = adjusted[:, :, axes]
    check(np.all(signed(xy) * signed(projected) > 0), "Winding changed")
    left = shapely.difference(panel, cover)
    made = shapely.union_all(shapely.polygons(projected))
    extra = abs(made.area - np.abs(signed(projected)).sum() / 2)
    scale = max(abs(n))
    error = (made.symmetric_difference(left).area + extra) / scale
    removed = (panel.area - left.area) / scale
    check(error < 1.0e-9 and removed > 1.0e-9, "Unexpected coverage after trimming")
    fields = {key: values[parents].copy() for key, values in body.charts.items()}
    # Keep every corner, normal and UV exactly. Bound the offset relative
    # to each original affine map separately, including both diagonal sides.
    uv = fields["UV"]
    drift = (
        max(np.max(abs(layer_weights(x, y) @ tex - tex)) for x, y, tex in zip(xy, projected, uv, strict=True))
        * 4096
    )
    check(drift < 1 / 32, "Unacceptable chart drift")
    op = Partition(parents, above, points, fields, float(removed), float(error), float(gap))
    return op, dict(edge_displacement_m=float(max(motion)), uv_drift_at_4096_px=float(drift))
