"""Repack only invalid native window islands, retaining each 5x5 room assignment."""

import cv2
import shapely
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from geometry import area_uv, overlap_mask
from static_fbx import prop
from pack import require


def islands(m, t):
    key = np.column_stack((m.indices, t.reshape(-1, 2)))
    _, ids = np.unique(key, axis=0, return_inverse=True)
    tri = ids.reshape(-1, 3)
    graph = coo_matrix((np.ones(tri.size, np.uint8), (tri.ravel(), np.roll(tri, 1, axis=1).ravel())))
    return connected_components(graph, directed=False)[1][tri[:, 0]]


def separate_slivers(uv, room, overlap, clearance):
    """Separate precision overlaps by minimum translation, without changing UV scale.

    Use a small guard for single-precision import. Reject overlapping charts which
    would require a visible translation or a room change.
    """
    out = uv.copy()
    for _ in range(160):
        ids = np.flatnonzero(overlap)
        if not len(ids):
            rounded = out.astype(np.float32).astype(float)
            if (
                np.abs(out - uv).max() < 1e-5
                and (np.floor(out * 5) == room[:, None]).all()
                and (np.floor(rounded * 5) == room[:, None]).all()
                and (np.abs(area_uv(rounded)) > 1e-14).all()
                and not overlap_mask(rounded).any()
            ):
                return out
            return None
        polys = shapely.polygons(out[ids])
        x, y = shapely.STRtree(polys).query(polys)
        x, y = x[x < y], y[x < y]
        intersect = shapely.area(shapely.intersection(polys[x], polys[y])) > 1e-13
        for a, b in zip(ids[x[intersect]], ids[y[intersect]]):
            pair = out[[a, b]]
            edges = (np.roll(pair, -1, axis=1) - pair).reshape(-1, 2)
            axis = np.column_stack((-edges[:, 1], edges[:, 0]))
            axis /= np.linalg.norm(axis, axis=1)[:, None]
            projection = pair @ axis.T
            high, low = projection.max(1), projection.min(1)
            dist = np.concatenate([high[0] - low[1], high[1] - low[0]])
            i = int(dist.argmin())
            if dist[i] < 0:
                continue
            if dist[i] > 1.8e-5:
                return None
            shift = axis[i % 6] * (1 if i < 6 else -1) * (0.5 * dist[i] + clearance)
            # Whole multiples of a float32 unit between 0.5 and 1 keep
            # translations exactly representable at smaller coordinates.
            shift = np.rint(shift * 2**24) / 2**24
            out[a] -= shift
            out[b] += shift
        if np.abs(out - uv).max() >= 1e-5:
            return None
        overlap = overlap_mask(out)
    return None


def repack(m):
    require(m.info["axes"][1] == 2 and (m.sizes == 3).all(), "Window projection layout")
    uv = m.uv.reshape(-1, 3, 2)
    xyz = m.position[m.indices.reshape(-1, 3)]
    height = xyz[:, :, 1]
    y = uv[:, :, 1]
    downward = ((height - height.mean(1, keepdims=True)) * (y - y.mean(1, keepdims=True))).sum(1) < -1e-10
    bad = np.abs(area_uv(uv)) <= 1e-14
    overlap = ~bad
    overlap[~bad] = overlap_mask(uv[~bad])
    room = np.floor(uv.mean(1) * 5).astype(int)
    require(room.min() >= 0 and room.max() < 5, "Outside room grid")
    crossing = (np.floor(uv * 5) != room[:, None]).any(axis=(1, 2))
    if downward.any() and not (bad | crossing | overlap).any():
        # A fully upside-down pane can be turned 180 degrees inside its own
        # bounding rectangle. No unfolding or change of room is necessary.
        g = islands(m, uv)
        rotated = uv.copy()
        for label in np.unique(g[downward]):
            where = g == label
            if downward[where].all():
                t = uv[where].reshape(-1, 2)
                rotated[where] = t.min(0) + t.max(0) - uv[where]
        y2 = rotated[:, :, 1]
        up = ((height - height.mean(1, keepdims=True)) * (y2 - y2.mean(1, keepdims=True))).sum(1)
        if (
            (up >= -1e-10).all()
            and (np.floor(rotated * 5) == room[:, None]).all()
            and not overlap_mask(rotated).any()
        ):
            return rotated, int(downward.sum())
    # A second triangulation often introduces microscopic overlaps at a T-junction.
    # Try a uniform inset before relocating any charts, preserving aspect and room.
    if overlap.any() and not (bad | crossing | downward).any():
        for clearance in (1.25e-7, 4e-7):
            fixed = separate_slivers(uv, room, overlap, clearance)
            if fixed is not None:
                return fixed, int(np.any(fixed != uv, axis=(1, 2)).sum())
        center = uv.mean(axis=1, keepdims=True)
        trial = uv.copy()
        active = overlap.copy()
        for amount in (0.00001, 0.00005, 0.00025, 0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75):
            candidate = uv[active] + amount * (center[active] - uv[active])
            possible = np.abs(candidate - uv[active]).max(axis=(1, 2)) < 1e-5
            trial[np.flatnonzero(active)[possible]] = candidate[possible]
            active = overlap_mask(trial)
            if not active.any() and (np.abs(area_uv(trial)) > 1e-14).all():
                return trial, int(overlap.sum())
    group = islands(m, uv)
    affected = np.isin(group, np.unique(group[overlap | bad | downward | crossing]))
    out = uv.copy()
    for key in np.unique(room[affected], axis=0):
        selected = np.all(room == key, axis=1)
        tasks = []
        for label in np.unique(group[affected & selected]):
            ids = np.flatnonzero((group == label) & selected)
            t = uv[ids].copy()
            if (bad[ids] | downward[ids]).any() or overlap_mask(t).any():
                # Project only a planar wall, preserving world up. A folded island
                # requires manual seams, it cannot be fixed by arbitrary stretching.
                p = xyz[ids]
                normals = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
                front = normals.sum(axis=0)
                front /= max(np.linalg.norm(front), 1e-15)
                require(
                    np.abs(front[1]) < 0.2
                    and (normals @ front > 0.985 * np.linalg.norm(normals, axis=1)).all(),
                    "Folded or sloped window",
                )
                right = np.cross([0, 1, 0], front)
                right /= np.linalg.norm(right)
                t = np.stack((p @ right, p[:, :, 1]), axis=-1)
                expected = np.ptp(uv[ids].reshape(-1, 2), axis=0).max()
                t *= max(expected, 0.002) / np.ptp(t.reshape(-1, 2), axis=0).max()
            t -= t.reshape(-1, 2).min(0)
            span = t.reshape(-1, 2).max(0)
            require(np.min(span) > 1e-11, "Window has no area")
            tasks.append((ids, t, span))
        arrange(key, uv[selected & ~affected], tasks, out)
    require((np.floor(out.mean(1) * 5) == room).all(), "Window changed rooms")
    require(not overlap_mask(out).any() and (np.abs(area_uv(out)) > 1e-14).all(), "Window UV overlap")
    return out, int(affected.sum())


def arrange(key, static, tasks, out, res=768):
    """Place planar islands inside one room, avoiding all untouched UVs."""
    blocked = np.zeros((res, res), np.uint8)
    blocked[:14, :] = blocked[-14:, :] = 1
    blocked[:, :14] = blocked[:, -14:] = 1
    for poly in ((static * 5 - key) * res).round().astype(np.int32):
        cv2.fillConvexPoly(blocked, poly, 1)
    blocked = cv2.dilate(blocked, np.ones((5, 5), np.uint8))
    for ids, t, span in sorted(tasks, key=lambda x: -x[2].prod()):
        integral = cv2.integral(blocked)
        for factor in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1):
            width, height_px = np.ceil(span * 5 * res * factor).astype(int) + 5
            if max(width, height_px) >= res:
                continue
            occupied = integral[height_px:, width:] + integral[:-height_px, :-width]
            occupied -= integral[:-height_px, width:] + integral[height_px:, :-width]
            available = occupied == 0
            if not available.any():
                continue
            y0, x0 = np.unravel_index(available.argmax(), available.shape)
            blocked[y0 : y0 + height_px, x0 : x0 + width] = 1
            out[ids] = (key + (np.array([x0, y0]) + 2) / res) / 5 + t * factor
            break
        else:
            raise ValueError("No free space in original room")


def put_uv(geo, uv):
    layer = geo.one("LayerElementUV")
    require(layer.one("MappingInformationType").get() == "ByPolygonVertex", "UV layer")
    layer.one("ReferenceInformationType").raw = [prop("Direct")]
    layer.children = [n for n in layer.children if n.name != "UVIndex"]
    layer.one("UV").put(uv)
