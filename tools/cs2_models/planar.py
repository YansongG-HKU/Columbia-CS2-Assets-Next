"""Dissolve coplanar subdivisions only where shader samples or the affine UV map match."""

from collections import defaultdict

import numpy as np
from PIL import Image
import shapely
from scipy.spatial import cKDTree

from geometry import area_uv
from surfaces import normal, retain
from backing import append
from pack import require


def swatches(uv, maps, relief=True):
    """Group minor surface variation only within the same padded chart. No cross-material assignment."""
    boxes = np.column_stack((uv.min(1), uv.max(1)))
    # Several buildings use a repeated material swatch anchored at
    # the same corner with different face-dependent crop extents.
    anchors, inverse = np.unique(boxes[:, :2], axis=0, return_inverse=True)
    upper = np.zeros_like(anchors)
    np.maximum.at(upper, inverse.ravel(), boxes[:, 2:])
    regions = np.column_stack((anchors, upper))
    hashes = [[] for _ in regions]
    check = np.ones(len(hashes), bool)
    varied = np.zeros(len(hashes), bool)
    for role, path in maps.items():
        if not check.any():
            break
        with Image.open(path) as image:
            side = image.width
            x, y = np.floor(regions[:, :2] * side - 0.5).astype(int).T
            u, v = (np.ceil(regions[:, 2:] * side - 0.5).astype(int) + 1).T
            check &= (x >= 0) & (y >= 0) & (u <= side) & (v <= side)
            for i in np.flatnonzero(check):
                tile = image.crop((int(x[i]), int(side - v[i]), int(u[i]), int(side - y[i])))
                limits = tile.getextrema()
                span = max(hi - lo for lo, hi in limits[:3])
                allowed = {"BaseColor": 58, "Emissive": 0, "ControlMask": 0, "MaskMap": 1, "Normal": 34}
                if role == "Normal" and (
                    limits[2][0] < 249 or any(max(abs(lo - 128), abs(hi - 128)) > 17 for lo, hi in limits[:2])
                ):
                    check[i] = False
                if span > (allowed[role] if relief else 0):
                    check[i] = False
                if len(limits) == 4 and limits[3][1] - limits[3][0] > (
                    5 if role == "MaskMap" and relief else 0
                ):
                    check[i] = False
                varied[i] |= any(lo != hi for lo, hi in limits)
                hashes[i].extend(lo for lo, _ in limits)
    return [
        (("chart", int(i)) if varied[i] else tuple(hashes[i])) if check[i] else None for i in inverse.ravel()
    ]


def simplify(mesh, maps):
    tri = mesh.position[mesh.indices.reshape(-1, 3)]
    uv = mesh.uv.reshape(-1, 3, 2)
    vn = mesh.normal.reshape(-1, 3, 3)
    n = normal(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
    axes = np.abs(n).argmax(1)
    planar = (np.sum(vn * n[:, None, :], axis=2) > 0.999999).all(1)
    keys = np.column_stack((n.round(4), (n * tri[:, 0]).sum(1).round(4)))
    groups = defaultdict(list)
    swatch = swatches(uv, maps)
    for axis in range(3):
        ids = np.flatnonzero((axes == axis) & planar)
        xyz = tri[ids][:, :, [i for i in range(3) if i != axis]]
        transform = np.linalg.solve(np.concatenate([xyz, np.ones((*xyz.shape[:2], 1))], axis=-1), uv[ids])
        for i, coeff in zip(ids, transform):
            mode = (
                (("chart" if swatch[i][0] == "chart" else "flat"), swatch[i])
                if swatch[i]
                else ("affine", tuple(coeff.ravel().round(5)))
            )
            groups[axis, tuple(keys[i]), mode].append(i)
    keep = np.ones(len(tri), bool)
    extra = []
    charts = []
    counts = defaultdict(int)
    for (axis, plane, mode), ids in groups.items():
        if len(ids) < 3:
            continue
        points = tri[ids]
        origin = points[0, 0]
        # Keep arithmetic in world metres. Never move source vertices.
        if np.abs((points - origin) @ n[ids[0]]).max() > 1e-5:
            continue
        flat = [j for j in range(3) if j != axis]
        xy = points[:, :, flat]
        region = shapely.union_all(shapely.polygons(xy))
        poly = shapely.simplify(region, 0.000003, preserve_topology=True)
        pieces = shapely.get_parts(shapely.constrained_delaunay_triangles(poly))
        if not 0 < len(pieces) < len(ids):
            continue
        q = shapely.get_coordinates(pieces).reshape(-1, 4, 2)[:, :3, :]
        if (np.abs(area_uv(q)) < 1e-10).any():
            continue
        error = shapely.symmetric_difference(region, shapely.union_all(pieces)).area
        if error > 1e-7 * max(1, region.area):
            continue
        # A constrained triangulation should only use boundary vertices.
        d, ii = cKDTree(xy.reshape(-1, 2)).query(q)
        if d.max() > 1e-9:
            continue
        rebuilt = points.reshape(-1, 3)[ii]
        cross = np.cross(rebuilt[:, 1] - rebuilt[:, 0], rebuilt[:, 2] - rebuilt[:, 0])
        reverse = (cross @ n[ids[0]]) < 0
        rebuilt[reverse] = rebuilt[reverse, ::-1]
        if mode[0] in ("flat", "chart"):
            reference = ids[np.argmax(np.abs(area_uv(uv[ids])))]
            tuv = np.tile(uv[reference], (len(pieces), 1, 1))
        else:
            matrix = xy.reshape(-1, 2)
            a = np.column_stack((matrix, np.ones(len(matrix))))
            target = uv[ids].reshape(-1, 2)
            if np.abs(a @ np.linalg.lstsq(a, target, rcond=None)[0] - target).max() > 1e-7:
                continue
            tuv = target[ii]
            tuv[reverse] = tuv[reverse, ::-1]
        if (np.abs(area_uv(tuv)) < 1e-13).any():
            continue
        keep[ids] = False
        extra.append(rebuilt)
        charts.append(tuv)
        counts[mode[0]] += len(ids) - len(rebuilt)
    if not extra:
        return None
    details = dict(
        kept_faces=int(keep.sum()),
        new_faces=sum(len(r) for r in extra),
        groups=len(extra),
        saved_by_chart=dict(counts),
    )
    return keep, np.vstack(extra), np.vstack(charts), details


def apply(geo, mesh, change):
    keep, world, charts, details = change
    require(len(world) == details["new_faces"], "Planar simplification record")
    local = (world - mesh.info["pivot_m"]) @ np.linalg.inv(mesh.info["world_linear"])
    retain(geo, keep)
    append(geo, local, charts)
