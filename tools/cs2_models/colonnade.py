"""Restore the Woodlawn Dining colonnade and both levels of glazing bars."""

import numpy as np
import shapely

from pack import require
from lod import component_ids, planar_ids
from surfaces import normal


def colonnade(main, octagons):
    # Work in the original local frame. A Blender XY plane is not horizontal
    # to the last decimal once the baked -90 degree FBX transform is applied.
    matrix = np.asarray(main.info["world_linear"])
    origin = np.asarray(main.info["pivot_m"])
    local = (main.position - origin) @ np.linalg.inv(matrix)
    ids = component_ids(main)
    labels, count = np.unique(ids, return_counts=True)
    labels = labels[count == 44]
    require(len(labels) == 42 and set(octagons) <= set(labels.tolist()), "Pier selection")
    sections = []
    levels = []
    for i in labels:
        points = local[main.indices.reshape(-1, 3)[ids == i]].reshape(-1, 3)
        lo, hi = points.min(0), points.max(0)
        require(np.allclose(hi - lo, [0.32, 0.32, 4.05], atol=0.00001, rtol=0), "Unexpected pier profile")
        centre = (hi + lo) * 0.5
        angle = np.arctan2(centre[1] - points[:, 1], points[:, 0] - centre[0])
        key = np.rint(angle * 4 / np.pi).astype(int) % 8
        n = 8 if i in octagons else 4
        outline = []
        for k in range(0, 8, 8 // n):
            pts = points[key == k, :2]
            require(len(pts) and np.ptp(pts, axis=0).max() < 0.00001, "Octagon registration")
            outline.append((pts.min(0) + pts.max(0)) * [0.5, -0.5])
        sections.append(shapely.Polygon(outline))
        levels.append((lo[2], hi[2]))
    require(np.max(np.ptp(levels, axis=0)) < 0.00002, "Nonuniform pier elevation")
    # Adjacent posts can intersect at a corner. Use the outer boundary
    # exactly once, including a single cap on each connected profile.
    gross = shapely.union_all(sections, grid_size=1e-6)
    polygons = shapely.get_parts(shapely.orient_polygons(gross))
    require(all(p.is_valid and p.area > 0 and not p.interiors for p in polygons), "Pier union")

    def level(ring, z):
        return np.column_stack((ring[:, 0], -ring[:, 1], np.full(len(ring), z))) @ matrix + origin

    faces = []
    charts = []
    for poly in polygons:
        columns = [levels[k] for k, p in enumerate(sections) if poly.contains(p.centroid)]
        require(columns and np.max(np.ptp(columns, axis=0)) < 0.000001, "Unrelated elevations")
        lo, hi = np.mean(columns, axis=0)
        outline = np.asarray(poly.exterior.coords)[:-1]
        floor = level(outline, lo)
        head = level(outline, hi)
        quads = np.stack((floor, head, np.roll(head, -1, axis=0), np.roll(floor, -1, axis=0)), axis=1)
        index = [[0, 1, 2], [0, 2, 3]]
        faces.extend(quads[:, index].reshape(-1, 3, 3))
        # Use the source limestone patch. Keep the main texel aspect
        # ratio, allowing for the taller sides without an intermediate seam.
        for length in np.linalg.norm(floor - np.roll(floor, -1, axis=0), axis=1):
            right = 0.004 + length * 0.242 / (hi - lo)
            charts.extend(np.array([[right, 0.004], [right, 0.246], [0.004, 0.246], [0.004, 0.004]])[index])
        tops = shapely.get_parts(shapely.constrained_delaunay_triangles(poly))
        require(abs(shapely.area(tops).sum() - poly.area) < 1.0e-9, "Pending cap coverage")
        scale = 0.225 / np.ptp(outline, axis=0).max()
        centre = np.asarray(poly.bounds).reshape(2, 2).mean(0)
        for part in shapely.orient_polygons(tops, exterior_cw=True):
            ring = np.asarray(part.exterior.coords)[:-1]
            faces.append(level(ring, hi))
            charts.append(0.125 + scale * (ring - centre))
    return np.asarray(faces), np.asarray(charts), len(polygons)


# Visibility-selected sides of thin bars. Each index identifies the first
# triangle of a coplanar pair in the locked Main stream. Cost used body,
# glass-door and silhouette coverage over 129 views at 512 pixels.
RECESSED = (
    4,
    16,
    19,
    22,
    25,
    31,
    37,
    40,
    41,
    118,
    121,
    125,
    136,
    137,
    142,
    143,
    160,
    161,
    167,
    172,
    178,
    184,
    185,
    190,
    191,
    196,
    203,
    214,
    215,
    220,
    221,
    226,
    227,
    233,
    238,
    244,
    245,
    250,
    257,
    263,
    268,
    274,
    280,
    281,
    292,
    298,
    299,
    305,
    316,
    328,
    334,
    335,
    346,
    352,
    353,
    370,
    371,
    382,
    401,
    402,
    713,
    714,
    725,
    743,
    749,
    750,
    767,
    768,
    785,
    786,
    797,
    802,
    803,
    934,
    935,
    940,
    947,
    948,
    989,
    990,
    1007,
    1008,
    1067,
    1068,
    1086,
    1145,
    1146,
    1151,
    1163,
    1164,
    1182,
    1199,
    1200,
    1295,
    1296,
    1302,
    1308,
    1315,
    1327,
    1332,
    1333,
    1339,
    1350,
    1386,
    1391,
    1392,
    1522,
    1525,
    1543,
    1548,
    1549,
    1555,
    1632,
    1633,
    1645,
    1651,
    1656,
    1657,
    1667,
    1668,
    1675,
    1678,
    1680,
    1693,
    1708,
    1733,
    1734,
    1746,
    1747,
    1776,
    1786,
    1789,
    1799,
    1805,
    1807,
    1839,
    1845,
    1846,
    1856,
    1861,
    1867,
    1870,
    1879,
    1880,
    1893,
    1917,
    1933,
    1941,
    1942,
    1946,
    1947,
    1957,
    1964,
    1966,
    1971,
    1975,
    1990,
)


def dining(main, pieces):
    t, g, q, n, size, c = pieces(main)
    x, y, z = size.T
    normals = np.abs(normal(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]))[:, 1])
    trim = (n == 12) & (
        ((y > 3.9) & (y < 4.1) & (x < 0.09)) | ((y < 1.1) & (y > 1.0) & (x < 0.05) & (z < 0.05))
    )
    require(trim.sum() == 170, "Woodlawn vertical bars")
    posts = np.isin(g, q[trim])
    ends = (
        np.isin(g, q[(n == 12) & (y < 0.1) & (z > 2.0)])
        & (normals < 0.01)
        & (np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) < 0.12)
    )
    keep = ~(np.isin(g, q[n == 44]) | (posts & (normals > 0.99)) | ends)
    f = planar_ids(main)
    drop = np.isin(f, f[list(RECESSED)])
    require(
        drop.sum() == 314 and np.all(keep[drop] & posts[drop]) and np.bincount(g[drop]).max() <= 4,
        "Vertical bar side budget",
    )
    keep[drop] = False
    # Retain all eight original directions where the window support rays
    # reach an octagon. Other piers retain all four compass extremities.
    octagons = [36, 46, 51, 57, 70, 81, 157]
    faces, uv, profiles = colonnade(main, octagons)
    require(profiles == 37 and len(faces) == 505 and keep.sum() == 1936, "Pier geometry")
    return (
        keep,
        faces,
        uv,
        dict(
            authored_piers=42,
            octagons=len(octagons),
            joined_sections=profiles,
            lower_vertical_bars=115,
            upper_vertical_bars=55,
            removed_side_pairs=len(RECESSED),
        ),
    )
