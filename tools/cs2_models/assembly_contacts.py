"""Visibility at adjacent buildings and attached props, in their measured common frame."""

from itertools import combinations
from types import SimpleNamespace

import numpy as np

from coincidence import intersecting
from depth_check import oriented, SEPARATION, sample
from lod import project, raster
from pack import require
from surface_plan import angles
from surface_review import holdouts, profile


def views(bridge=False):
    # Distinct camera lattice challenges choice of adjacent wall and far LOD.
    return [
        *angles(bridge),
        (384, holdouts(bridge)),
        (768, [(az, h) for h in (17, 45, 72) for az in range(5, 360, 15)]),
    ]


def nearby(t, lo, hi):
    return np.flatnonzero(((t.min(1) <= hi + SEPARATION) & (t.max(1) >= lo - SEPARATION)).all(1))


def cross(bodies):
    points = {k: m.position[m.indices.reshape(-1, 3)] for k, m in bodies.items()}
    boxes = {k: (v.min((0, 1)), v.max((0, 1))) for k, v in points.items()}
    for a, b in combinations(bodies, 2):
        low = np.maximum(boxes[a][0], boxes[b][0])
        high = np.minimum(boxes[a][1], boxes[b][1])
        if (low - high > SEPARATION).any():
            continue
        u, v = points[a], points[b]
        left, right = [nearby(t, low, high) for t in (u, v)]
        if not len(left) or not len(right):
            continue
        data = np.concatenate((u[left], v[right]))
        ids = np.r_[left, right]
        rows = np.array(intersecting(data, tolerance=SEPARATION, local=True), float).reshape(-1, 5)
        sel = rows[(rows[:, 0] < len(left)) & (rows[:, 1] >= len(left)) & (rows[:, 3] > 0)]
        if len(sel):
            sel[:, :2] = ids[sel[:, :2].astype(int)]
            yield a, b, sel


def scene(bodies):
    xyz = []
    tri = []
    offset = 0
    for m in bodies.values():
        xyz.append(m.position)
        tri.append(m.indices + offset)
        offset += len(m.position)
    return SimpleNamespace(position=np.vstack(xyz), indices=np.concatenate(tri))


def compare(before, after):
    a, b = scene(before), scene(after)
    reports = [profile(a, b, frames, res) for res, frames in views()]
    require(
        all(not (x["lost"] or x["added"] or x["pixels_over_threshold"]) for x in reports),
        "Joint changed silhouette or depth by more than tolerance",
    )
    return reports


def buffers(bodies, pairs):
    shifts = {}
    off = 0
    xyz = []
    faces = []
    norm = []
    uv = []
    for k, m in bodies.items():
        shifts[k] = sum(len(x) for x in faces)
        xyz.append(m.position)
        faces.append(m.indices.reshape(-1, 3) + off)
        norm.append(m.normal.reshape(-1, 3, 3))
        uv.append(m.uv.reshape(-1, 3, 2))
        off += len(m.position)
    xyz, faces, norm, uv = [np.concatenate(x, axis=0) for x in (xyz, faces, norm, uv)]
    mask = np.ones(len(faces), bool)
    planned = []
    for a, b, p in pairs:
        desc = a + "+" + b
        rows = p[:, :2].astype(np.int32) + np.array([shifts[a], shifts[b]], np.int32)
        require((rows[:, 0] < rows[:, 1]).all() and len(p) > 0, "Unexpected member order")
        planned.append((a, b, desc, rows))

    return xyz, faces, norm, uv, mask, planned


def inspect(bodies, maps, bridge=False, also=(), *, local_only=False):
    """Exhaustively intersect member pairs. Rasterize only if there is a geometric hit.

    The selected members are also checked internally, at the depth and scale
    of the entire assembly. local_only excludes cross-member contacts from
    this check while retaining all members in the depth buffer.
    """
    pairs = [] if local_only else list(cross(bodies))
    for key in also:
        local = oriented(bodies[key])
        if len(local):
            pairs.append((key, key, local))
    if not pairs:
        return dict(pairs={}, cameras=[], conflict=0), set()
    xyz, faces, norm, uv, mask, planned = buffers(bodies, pairs)
    result = {desc: np.zeros((len(rows), 4), np.int64) for a, b, desc, rows in planned}
    records = []
    internal = set()
    for res, angles0 in views(bridge):
        frames = []
        for az, el in angles0:
            view = project(xyz, az, el, res)
            _, depth = raster(view, faces, mask, res)
            total = np.zeros(depth.shape, np.uint8)
            for a, b, desc, rows in planned:
                data = sample(view, faces, uv, norm, maps[a], depth, rows, 0.00025, maps[b])
                result[desc][:, :3] += np.column_stack(data[:3])
                result[desc][:, 3] = np.maximum(result[desc][:, 3], data[3])
                if a == b:
                    internal.update(
                        (a, res, float(az), float(el), int(p)) for p in np.flatnonzero(data[4] & 6)
                    )
                else:
                    total |= data[4]
            frames.append([int(np.count_nonzero(total)), int(np.count_nonzero(total & 6))])
        records.append(
            dict(
                size=res,
                views=len(angles0),
                visible=sum(v[0] for v in frames),
                conflict=sum(v[1] for v in frames),
                peak=max(v[1] for v in frames),
            )
        )
    notes = {}
    for a, b, p in pairs:
        r = result[a + "+" + b]
        notes[a + "+" + b] = dict(
            internal=a == b,
            pairs=len(p),
            area_sum_m2=float(p[:, 2].sum()),
            visible_pairs=int((r[:, 0] > 0).sum()),
            conflict_pairs=int((r[:, 1:3].max(1) > 0).sum()),
            max_difference=int(r[:, 3].max()),
            color_hits=int(r[:, 1].sum()),
            normal_hits=int(r[:, 2].sum()),
        )
    return dict(
        pairs=notes,
        cameras=records,
        conflict=sum(r["conflict"] for r in records),
        local_conflict=len(internal),
    ), internal
