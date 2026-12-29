"""Measure coplanar triangle coverage in world metres, independent of UV space."""

import numpy as np
import shapely
from pack import require


def positive_intersection(a, b, precision=1.0e-12):
    """Separate shared edges before overlay, even with sub-ULP line drift.

    For two convex 2D triangles a separating axis, if any, is perpendicular
    to one of their six sides. Centre both sets to avoid dotting large offsets.
    """
    origin = a[:, :1]
    edges = np.concatenate([np.roll(p, 1, axis=1) - p for p in (a, b)], axis=1)
    axes = edges[:, :, [1, 0]] * [1.0, -1.0]
    axes /= np.linalg.norm(axes, axis=2, keepdims=True)
    x = (a - origin) @ axes.transpose(0, 2, 1)
    y = (b - origin) @ axes.transpose(0, 2, 1)
    margin = np.minimum(x.max(1), y.max(1)) - np.maximum(x.min(1), y.min(1))
    return np.all(margin > precision, axis=1)


def overlap_distance(corners, lower, upper, first, second, axis):
    """Maximum normal separation over a planar intersection polygon.

    Compare at all overlap vertices. The separation is linear on the
    projection. Extrapolation to remote endpoints of a long cornice
    would make the result depend on its triangulation.
    """
    flat = [k for k in range(3) if k != axis]

    def height(point, n):
        return point[:, axis] - np.sum((corners - point[:, flat]) * n[:, flat], axis=1) / n[:, axis]

    return np.abs(height(lower, first) - height(upper, second)) * np.maximum(
        abs(first[:, axis]), abs(second[:, axis])
    )


def intersecting(xyz, tolerance=1.0e-6, minimum_area=1.0e-9, local=False):
    """Report actual overlap, rejecting shared edges and perpendicular crossings.

    Pick the dominant projection per first triangle. Index all compatible
    partners to include near-45 degree normals on different sides of a tie.
    Require symmetric point-to-plane distances and parallel normals. Areas
    are divided by the projected scale and represent individual face pairs.
    """
    vect = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    length = np.linalg.norm(vect, axis=1)
    require(np.isfinite(length).all() and (length > 0).all(), "Degenerate coplanarity input")
    normal = vect / length[:, None]
    dominant = np.abs(normal).argmax(1)
    results = []
    for axis in range(3):
        allowed = np.flatnonzero(np.abs(normal[:, axis]) > 0.55)
        if not len(allowed):
            continue
        planar = xyz[allowed][:, :, [k for k in range(3) if k != axis]]
        polygons = shapely.polygons(planar)
        source = np.flatnonzero(dominant[allowed] == axis)
        tree = shapely.STRtree(polygons)
        for begin in range(0, len(source), 128):
            rows = source[begin : begin + 128]
            i, j = tree.query(polygons[rows])
            i = rows[i]
            earlier = i < j
            i, j = i[earlier], j[earlier]
            a, b = allowed[i], allowed[j]
            dot = np.einsum("ij,ij->i", normal[a], normal[b])
            same = (dot if local else np.abs(dot)) > 1.0 - 1.0e-8
            a, b = a[same], b[same]
            i, j, dot = i[same], j[same], dot[same]
            if not len(a):
                continue

            def plane_distance(x, y):
                return np.abs(np.einsum("ijk,ik->ij", xyz[x] - xyz[y, :1], normal[y])).max(1)

            if local:
                delta = np.einsum("ijk,ik->ij", xyz[a] - xyz[b, :1], normal[b])
                dist = np.maximum(delta.min(1), -delta.max(1))
            else:
                dist = np.maximum(plane_distance(a, b), plane_distance(b, a))
            ids = np.flatnonzero(dist <= tolerance)
            if not len(ids):
                continue
            overlay = shapely.intersection(polygons[i[ids]], polygons[j[ids]])
            area = shapely.area(overlay) / np.abs(normal[a[ids], axis])
            candidates = np.flatnonzero(area > minimum_area)
            if len(candidates):
                good = positive_intersection(planar[i[ids[candidates]]], planar[j[ids[candidates]]])
                area[candidates[~good]] = 0
            if local and len(candidates):
                corners, index = shapely.get_coordinates(overlay[candidates], return_index=True)
                x, y = a[ids[candidates[index]]], b[ids[candidates[index]]]
                height = overlap_distance(corners, xyz[x, 0], xyz[y, 0], normal[x], normal[y], axis)
                dist[ids[candidates]] = 0.0
                np.maximum.at(dist, ids[candidates[index]], height)
                area[dist[ids] > tolerance] = 0
            for k in np.flatnonzero(area > minimum_area):
                n = ids[k]
                results.append((int(a[n]), int(b[n]), float(area[k]), bool(dot[n] > 0), float(dist[n])))
    return sorted(results)


def sheet_contact(mesh, label):
    """World-space pair area is a conservative sum, not union area.

    A 1 µm separation and a 1 cm² per-file budget are local numerical
    tolerances, distinct from the no-overlap rule for native UVs.
    """
    xyz = mesh.position[mesh.indices.reshape(-1, 3)]
    pairs = intersecting(xyz)
    area = sum(row[2] for row in pairs)
    require(area < 1.0e-4, "Coplanar shader coverage exceeds numerical budget " + label)
    return dict(pairs=len(pairs), pair_area_m2=float(area), opposing=sum(not row[3] for row in pairs))


def room_precision(mesh, label):
    from geometry import area_uv, overlap_faces
    from surfaces import normal

    xyz = mesh.position[mesh.indices.reshape(-1, 3)]
    uv = mesh.uv.astype(np.float32).astype(float).reshape(-1, 3, 2)
    area = np.abs(area_uv(uv))
    require(area.min() > 1.0e-14 and not overlap_faces(uv), "Float32 window overlap " + label)
    room = np.floor(mesh.uv * 5)
    require(
        np.array_equal(np.floor(uv * 5).reshape(-1, 2), room)
        and not np.ptp(room.reshape(-1, 3, 2), axis=1).any(),
        "Float32 window crosses room " + label,
    )
    # Covariance alone misses sideways mapping on a narrow triangle.
    # Check world-space V from the inverse UV derivative as well.
    delta = xyz[:, 1:] - xyz[:, :1]
    derivative = np.linalg.inv(uv[:, 1:] - uv[:, :1]) @ delta
    up = normal(derivative[:, 1])[:, 1]
    vertical = np.abs(normal(np.cross(delta[:, 0], delta[:, 1]))[:, 1]) < 0.001
    require(np.isfinite(up).all() and up.min() > 0, "Downward window in float32 " + label)
    return dict(
        min_uv_area=float(area.min()),
        min_v_up=float(up.min()),
        vertical_panels=int(vertical.sum()),
        vertical_below_095=int((vertical & (up < 0.95)).sum()),
        room_cells=len(np.unique(room, axis=0)),
        overlap=0,
    )
