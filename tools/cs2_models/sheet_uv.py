"""Metric projections for the untextured grass / water / glass shaders.

The world-to-UV differential on each triangle should be a similarity (ratio
of the two singular values close to 1). This is an internal quality measure,
not a game limit. Window room IDs and authored PBR atlases are out of scope.
"""

from dataclasses import replace
import numpy as np
from geometry import area_uv, overlap_faces, overlap_mask
from lod import planar_ids
from pack import require
from surfaces import normal


def profile(xyz, uv):
    edges = xyz[:, 1:] - xyz[:, 0:1]
    area = area_uv(uv)
    result = dict(uv_area=round(float(np.abs(area).sum()), 10))
    good = np.abs(area) > 1.0e-14
    if not good.all():
        return dict(**result, collapsed=int((~good).sum()), max_stretch=None)
    s = np.linalg.svd(np.linalg.inv(uv[:, 1:] - uv[:, 0:1]) @ edges, compute_uv=False)
    stretch = s[:, 0] / s[:, 1]
    require(np.isfinite(stretch).all(), "Invalid sheet UV differential")
    return dict(
        **result,
        max_stretch=round(float(stretch.max()), 7),
        max_m_per_uv=round(float(s.max()), 7),
        min_m_per_uv=round(float(s.min()), 7),
    )


def flat_islands(mesh, xyz, grass):
    if grass:
        # Use a continuous top projection when the roof levels don't stack.
        plane = xyz[:, :, [0, 2]] * [1.0, -1.0]
        require((area_uv(plane) > 0).all(), "Grass should point up")
        if not overlap_faces(plane):
            return np.zeros(len(xyz), int), plane
        # Some independently rounded roofs overlap by micrometres.
        # Split those UVs at genuine seams instead of moving geometry.
    # Weld exact positions just for the adjacency test. Do not modify the FBX.
    vertices, inverse = np.unique(xyz.reshape(-1, 3), axis=0, return_inverse=True)
    ids = planar_ids(replace(mesh, position=vertices, indices=inverse.ravel()))
    normals = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    axis = np.zeros((ids.max() + 1, 3))
    np.add.at(axis, ids, normals)
    axis = normal(axis)
    up = np.tile([0.0, 1.0, 0.0], (len(axis), 1))
    up[np.abs(axis[:, 1]) > 0.999] = [0.0, 0.0, -1.0]
    across = normal(np.cross(up, axis))
    basis = np.stack([across, np.cross(axis, across)], axis=2)
    plane = xyz @ basis[ids]
    require((area_uv(plane) > 0).all(), "Glass UV winding")
    return ids, plane


def separate(ids, plane):
    # Several independent faces meet in T-joints. Exact projection may
    # overlap by a fraction of a pixel there. Isolate only conflicting faces
    # without nudging any world point. Skinny slivers have their long side
    # horizontal near V=0, retaining float32 precision across the altitude.
    import shapely

    extent = plane.max((0, 1)) - plane.min((0, 1))
    # Separate island boxes before querying to avoid unrelated coincident walls.
    polys = shapely.polygons(plane + np.column_stack((ids * (extent[0] + 1), ids * 0.0))[:, None, :])
    a, b = shapely.STRtree(polys).query(polys)
    keep = (a < b) & (ids[a] == ids[b])
    a, b = a[keep], b[keep]
    discard = shapely.area(shapely.intersection(polys[a], polys[b])) > 1.0e-13
    edge = np.roll(plane, -1, axis=1) - plane
    lengths = np.linalg.norm(edge, axis=2)
    altitude = 2 * area_uv(plane) / lengths.max(1)
    skinny = altitude < max(np.linalg.norm(extent), 1.0) * 1.5e-5
    split = skinny.copy()
    split[b[discard]] = True
    labels = ids.copy()
    labels[split] = labels.max() + 1 + np.arange(split.sum())
    labels = np.unique(labels, return_inverse=True)[1].ravel()
    if skinny.any():
        v = edge[skinny, lengths[skinny].argmax(1)]
        x = normal(v)
        y = x[:, ::-1] * [-1.0, 1.0]
        plane[skinny] = plane[skinny] @ np.stack((x, y), axis=2)
    return labels, plane, np.unique(labels[skinny])


def shelves(extents, priority):
    # Next fit decreasing height. A single unconstrained rectangle packing
    # grew to thousands of metres along one axis on the domed library.
    # Reserve the first row(s) for high aspect ratio slivers.
    ordinary = ~np.isin(np.arange(len(extents)), priority)
    order = np.lexsort((-extents[:, 0], np.where(ordinary, -extents[:, 1], extents[:, 0]), ordinary))
    width = max(float(extents[:, 0].max()), float(np.sqrt(np.prod(extents, axis=1).sum())))
    best = float("inf")
    for factor in (1.0, 1.04, 1.08, 1.12, 1.2):
        pos = np.empty_like(extents)
        x = y = height = 0.0
        for i in order:
            w, h = extents[i]
            limit = width * factor if ordinary[i] else width * 0.04
            if (x and x + w > limit) or (0 < len(priority) < len(order) and i == order[len(priority)]):
                y += height
                x = height = 0.0
            pos[i] = (x, y)
            x += w
            height = max(height, h)
        span = (pos + extents).max()
        if span < best:
            best = span
            final = pos
    return final


def pack(ids, plane, priority):
    count = int(ids.max()) + 1
    low = np.full((count, 2), np.inf)
    high = np.full((count, 2), -np.inf)
    np.minimum.at(low, ids, plane.min(1))
    np.maximum.at(high, ids, plane.max(1))
    extents = high - low
    require((extents > 1.0e-8).all(), "Collapsed chart")
    sides = np.maximum(extents.max(), np.sqrt(extents.prod(axis=1).sum()))
    gap = sides / 2048
    pos = shelves(extents + gap, priority)
    uv = plane + (pos - low)[ids, None]
    return 0.0002 + 0.9996 * uv / uv.max()


def unwrap(mesh, stem, force=False):
    require(stem.endswith(("_Gra", "_Gls", "_Wat")) and (mesh.sizes == 3).all(), "Shader charts")
    xyz = mesh.position[mesh.indices.reshape(-1, 3)]
    old = mesh.uv.reshape(-1, 3, 2)
    before = profile(xyz, old)
    if (
        not force
        and before["max_stretch"] is not None
        and before["max_stretch"] <= 1.01
        and before["uv_area"] >= 0.001
    ):
        return old, {}
    require(not stem.endswith("_Wat"), "Unreviewed water topology")
    coords, stats = map_sheets(mesh, xyz, stem)
    return coords, dict(before=before, **stats)


def map_sheets(mesh, xyz, stem):
    ids, plane = flat_islands(mesh, xyz, stem.endswith("_Gra"))
    ids, plane, priority = separate(ids, plane)
    for attempt in range(8):
        coords = pack(ids, plane, priority)
        rounded = coords.astype(np.float32).astype(np.float64)
        bad = overlap_mask(rounded) | overlap_mask(coords)
        if not bad.any():
            break
        # New collisions are possible in float32 at T junctions. Move only
        # those faces to independent atlas cells, retaining world vertices.
        marked = np.isin(ids, priority)
        ids[bad] = ids.max() + 1 + np.arange(bad.sum())
        ids = np.unique(ids, return_inverse=True)[1].ravel()
        priority = np.unique(ids[marked])
    after = profile(xyz, rounded)
    require(
        after["max_stretch"] is not None and after["max_stretch"] <= 1.01, f"Float32 stretch {stem} {after}"
    )
    require((area_uv(rounded) > 1.0e-14).all() and not overlap_faces(rounded), "Sheet UV overlap " + stem)
    require(not bad.any(), "Sheet seams could not be separated " + stem)
    return coords, dict(after=after, islands=int(ids.max()) + 1)


def verify_import_precision(raw, mesh, stem):
    """Exercise the local float32 vertex and UV streams before Blender import.

    The world transform is a rotation and uniform scale. Singular value
    ratios are unchanged by these operations. Use *local* FBX coordinates:
    rounding the transformed world coordinates would test a different mesh.
    """
    from static_fbx import parse_fbx
    from surfaces import streams

    geo = parse_fbx(raw)[0].one("Objects").one("Geometry")
    vertices, tri = streams(geo)
    require(
        np.array_equal(tri.ravel(), mesh.indices) and stem.endswith(("_Gra", "_Gls", "_Wat")),
        "Unexpected surface mesh " + stem,
    )
    xyz = vertices[tri].astype(np.float32).astype(float)
    uv = mesh.uv.reshape(-1, 3, 2).astype(np.float32).astype(float)
    stats = profile(xyz, uv)
    require(
        stats["max_stretch"] is not None and stats["max_stretch"] <= 1.01 and not overlap_faces(uv),
        "Float32 surface distortion or overlap " + stem,
    )
    return stats
