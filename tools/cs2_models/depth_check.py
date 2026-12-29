"""Nearest same-plane fragments at deterministic upper-hemisphere views.

Samples cover body geometry only. Shared edges and back-to-back interiors
are not counted. This is a test for ambiguous visible material assignment,
not a simulation of the game's depth buffer or texture filtering.
"""

import numpy as np
from numba import njit
from lod import raster, project, VIEWS, VERIFY
from coincidence import intersecting
from pack import require

SEPARATION = 2.0e-5
SECOND = [v for v in VERIFY if v not in VIEWS]


@njit(cache=True)
def sample(screen, tri, uv, normals, rgb, depth, pairs, tol, second=None):
    """Visit pairs directly. Three coincident panels may share one depth winner."""
    h, w = depth.shape
    coverage = np.zeros((h, w), np.uint8)
    witness = np.zeros(len(pairs), np.int32)
    strong = np.zeros(len(pairs), np.int32)
    normal_conflict = np.zeros(len(pairs), np.int32)
    maximum = np.zeros(len(pairs), np.int32)
    scale = rgb.shape[0]
    other = rgb if second is None else second
    scale2 = other.shape[0]
    for lo in range(len(pairs)):
        i, j = pairs[lo]
        a, b, c = tri[i]
        x, y, z = screen[a]
        dx, dy, dz = screen[b, 0] - x, screen[b, 1] - y, screen[b, 2] - z
        ex, ey, ez = screen[c, 0] - x, screen[c, 1] - y, screen[c, 2] - z
        area = dx * ey - dy * ex
        if area <= 1.0e-12:
            continue
        aj, bj, cj = tri[j]
        u, t, r0 = screen[aj]
        d, e = screen[bj, 0] - u, screen[bj, 1] - t
        f, g = screen[cj, 0] - u, screen[cj, 1] - t
        size = d * g - e * f
        if size <= 1.0e-12:
            continue
        x0 = max(
            0, int(np.ceil(max(min(x, screen[b, 0], screen[c, 0]), min(u, screen[bj, 0], screen[cj, 0]))))
        )
        x1 = min(
            w - 1,
            int(np.floor(min(max(x, screen[b, 0], screen[c, 0]), max(u, screen[bj, 0], screen[cj, 0])))),
        )
        y0 = max(
            0, int(np.ceil(max(min(y, screen[b, 1], screen[c, 1]), min(t, screen[bj, 1], screen[cj, 1]))))
        )
        y1 = min(
            h - 1,
            int(np.floor(min(max(y, screen[b, 1], screen[c, 1]), max(t, screen[bj, 1], screen[cj, 1])))),
        )
        for iy in range(y0, y1 + 1):
            for ix in range(x0, x1 + 1):
                v = ((ix - x) * ey - (iy - y) * ex) / area
                wgt = (dx * (iy - y) - dy * (ix - x)) / area
                if min(v, wgt, 1 - v - wgt) <= 1.0e-7:
                    continue
                dist = z + v * dz + wgt * ez
                if abs(dist - depth[iy, ix]) > tol:
                    continue
                vs = ((ix - u) * g - (iy - t) * f) / size
                ws = (d * (iy - t) - e * (ix - u)) / size
                if min(vs, ws, 1 - vs - ws) <= 1.0e-7:
                    continue
                dist2 = r0 + vs * (screen[bj, 2] - r0) + ws * (screen[cj, 2] - r0)
                if abs(dist2 - depth[iy, ix]) > tol:
                    continue
                witness[lo] += 1
                coverage[iy, ix] |= 1
                s0, s1 = 0, 0
                t0, t1 = 0, 0
                for r in range(2):
                    p = (1 - v - wgt) * uv[i, 0, r] + v * uv[i, 1, r] + wgt * uv[i, 2, r]
                    q = (1 - vs - ws) * uv[j, 0, r] + vs * uv[j, 1, r] + ws * uv[j, 2, r]
                    a1 = min(scale - 1, max(0, int(p * scale)))
                    a2 = min(scale2 - 1, max(0, int(q * scale2)))
                    if r == 0:
                        s0, s1 = a1, a2
                    else:
                        t0, t1 = scale - 1 - a1, scale2 - 1 - a2
                delta = 0
                for ch in range(3):
                    diff = np.int32(rgb[t0, s0, ch]) - np.int32(other[t1, s1, ch])
                    delta = max(delta, abs(diff))
                maximum[lo] = max(maximum[lo], delta)
                if delta >= 12:
                    strong[lo] += 1
                    coverage[iy, ix] |= 2
                dot, na, nb = 0.0, 0.0, 0.0
                for r in range(3):
                    p = (1 - v - wgt) * normals[i, 0, r] + v * normals[i, 1, r] + wgt * normals[i, 2, r]
                    q = (1 - vs - ws) * normals[j, 0, r] + vs * normals[j, 1, r] + ws * normals[j, 2, r]
                    dot += p * q
                    na += p * p
                    nb += q * q
                if dot < 0.99619469809 * np.sqrt(na * nb):
                    normal_conflict[lo] += 1
                    coverage[iy, ix] |= 4
    return witness, strong, normal_conflict, maximum, coverage


def survey(mesh, rgb, pairs, res=512, angles=VIEWS):
    tri = mesh.indices.reshape(-1, 3)
    require(len(mesh.normal) == len(mesh.uv) == tri.size and (mesh.sizes == 3).all(), "Triangle attributes")
    require(rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.shape[0] == rgb.shape[1], "Expected square RGB")
    uv = mesh.uv.reshape(-1, 3, 2)
    normals = mesh.normal.reshape(-1, 3, 3)
    inputs = np.asarray(pairs).reshape(-1, 2)
    count = len(inputs)
    if count:
        require(
            inputs.min() >= 0 and inputs.max() < len(tri) and (inputs[:, 0] < inputs[:, 1]).all(), "Pair ids"
        )
    inputs = np.ascontiguousarray(inputs, dtype=np.int32)
    totals = np.zeros((4, count), np.int64)
    frames = []
    if count:
        for a, h in angles:
            view = project(mesh.position, a, h, res)
            owner, depth = raster(view, tri, np.ones(len(tri), bool), res)
            stats = sample(view, tri, uv, normals, rgb, depth, inputs, 2.5e-4)
            for i in range(3):
                totals[i] += stats[i]
            totals[3] = np.maximum(totals[3], stats[3])
            flags = stats[-1]
            frames.append(
                [
                    int(np.count_nonzero(owner >= 0)),
                    int(np.count_nonzero(flags)),
                    int(np.count_nonzero(flags & 2)),
                    int(np.count_nonzero(flags & 4)),
                    int(np.count_nonzero(flags & 6)),
                ]
            )
    return totals.T, np.asarray(frames, dtype=np.int32).reshape(-1, 5)


def oriented(mesh):
    t = mesh.position[mesh.indices.reshape(-1, 3)]
    rows = np.array(intersecting(t, tolerance=SEPARATION, local=True), float).reshape(-1, 5)
    return rows[rows[:, 3] > 0]


def summarize(rows, witness, frames):
    fractions = frames[:, 1:] / np.maximum(frames[:, :1], 1)
    unique = np.count_nonzero(witness[:, :3], axis=0).tolist()
    return dict(
        coplanar_pairs=len(rows),
        visible_pairs=unique[0],
        colour_pairs=unique[1],
        normal_pairs=unique[2],
        conflict_pairs=int(np.count_nonzero(witness[:, 1:3].max(1))),
        peak_fraction=float(fractions[:, -1].max(initial=0.0)),
        occupied_pixels=int(frames[:, 0].sum()),
        conflict_pixels=int(frames[:, -1].sum()),
        max_channel_difference=int(witness[:, 3].max(initial=0)),
    )


def probes(mesh, palette, pairs, res=512, angles=VIEWS):
    ids = pairs[:, :2].astype(int)
    witness, frames = survey(mesh, palette, ids, res, angles)
    return witness, summarize(pairs, witness, frames)


def correspondence(raw, shown):
    """Link unchanged triangles in a virtual alpha inspection to their physical indices.

    Any expanded triangle is immutable. Never edit a partly transparent FBX
    face or use a virtual face as a complete opaque occluder.
    """
    if raw is shown:
        return np.arange(len(raw.sizes))

    def keys(mesh):
        items = np.column_stack((mesh.position[mesh.indices], mesh.normal, mesh.uv)).reshape(-1, 24)
        return np.ascontiguousarray(items, dtype=np.float64).view("V192").ravel()

    a, b = keys(raw), keys(shown)
    order = np.argsort(a)
    first = np.searchsorted(a, b, sorter=order)
    last = np.searchsorted(a, b, side="right", sorter=order)
    mask = last - first == 1
    ids = np.full(len(b), -1, dtype=int)
    ids[mask] = order[first[mask]]
    require(np.unique(ids[mask]).size == mask.sum(), "Ambiguous physical faces")
    return ids
