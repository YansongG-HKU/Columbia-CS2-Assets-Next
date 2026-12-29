"""Find precisely where named lots are crossed, including overhang above grade."""

import numpy as np

from geometry import read_mesh
from pack import check_name, require, sha

BUFFER = 0.001
SIDES = ((0, -1, "X_min"), (0, 1, "X_max"), (2, -1, "Z_min"), (2, 1, "Z_max"))
FIELDS = [
    "project",
    "asset",
    "tier",
    "mesh",
    "fbx_sha256",
    "boundary",
    "grid_edge_m",
    "max_overhang_m",
    "lowest_y_m",
    "highest_y_m",
    "transverse_axis",
    "from_m",
    "to_m",
    "centered_cells_x",
    "centered_cells_z",
    "editor",
]


def clip(tri, axis, sign, bound):
    """Project each triangle clipped to the outside of this half-plane onto the lot edge."""
    require(axis in (0, 2) and sign in (-1, 1) and bound > 0, "Invalid lot side")
    dist = sign * tri[:, :, axis] - bound
    which = dist.max(axis=1) > BUFFER
    if not which.any():
        return None
    xyz = tri[which]
    d = dist[which] - BUFFER
    # All extrema of a clipped triangle are original vertices or edge intersections.
    other = 2 - axis
    keep = d >= 0
    low = np.where(keep, xyz[:, :, other], np.inf).min(1)
    high = np.where(keep, xyz[:, :, other], -np.inf).max(1)
    ymin = np.min(xyz[:, :, 1][keep])
    ymax = np.max(xyz[:, :, 1][keep])
    for a, b in ((0, 1), (1, 2), (2, 0)):
        rows = np.flatnonzero(keep[:, a] != keep[:, b])
        if not rows.size:
            continue
        frac = d[rows, a] / (d[rows, a] - d[rows, b])
        cut = xyz[rows, a] * (1 - frac[:, None]) + xyz[rows, b] * frac[:, None]
        low[rows] = np.minimum(low[rows], cut[:, other])
        high[rows] = np.maximum(high[rows], cut[:, other])
        ymin = min(ymin, cut[:, 1].min())
        ymax = max(ymax, cut[:, 1].max())
    segments = []
    for x, y in sorted(zip(low, high, strict=True)):
        if segments and x <= segments[-1][1] + 1e-5:
            segments[-1][1] = max(segments[-1][1], float(y))
        else:
            segments.append([float(x), float(y)])
    return dict(
        maximum=round(float(dist.max()), 6),
        low=round(float(ymin), 6),
        high=round(float(ymax), 6),
        spans=np.round(segments, 6).tolist(),
    )


def envelope(info):
    """Union of all FBX bounds over three tiers, including named shader meshes."""
    records = [r["after"] for r in info["meshes"].values()]
    lo = np.min([r["min_m"] for r in records], axis=0)[[0, 2]]
    hi = np.max([r["max_m"] for r in records], axis=0)[[0, 2]]

    def cells(width):
        return np.maximum(1, np.ceil((width - 0.0001) / 8)).astype(int).tolist()

    return dict(
        xz=[lo.tolist(), hi.tolist()],
        center=np.round((hi + lo) * 0.5, 6).tolist(),
        centered=cells(2 * np.maximum(np.abs(lo), np.abs(hi))),
        shifted=cells(hi - lo),
    )


def survey(root, info, placement, loaded=None):
    dims = placement.get("named_cells")
    if not dims:
        return []
    rows = []
    for key, r in info["meshes"].items():
        m = r["after"]
        limits = m["min_m"], m["max_m"]
        mesh = None
        for axis, sign, side in SIDES:
            edge = 4 * dims[axis // 2]
            if sign * limits[int(sign > 0)][axis] - edge < BUFFER - 1.0e-6:
                continue
            if mesh is None:
                if loaded and key in loaded:
                    mesh = loaded[key]
                else:
                    raw = (root / check_name(info["directory"]) / check_name(key + ".fbx")).read_bytes()
                    require(sha(raw) == r["output_sha256"], "Lot input drift " + key)
                    mesh = read_mesh(raw)
                tri = mesh.position[mesh.indices[mesh.triangles()]]
            row = clip(tri, axis, sign, edge)
            if row is None:
                continue
            require(
                abs(row["maximum"] - (sign * limits[int(sign > 0)][axis] - edge)) < 2.0e-6,
                key + " outer limit",
            )
            tier = "LOD2" if "_LOD2" in key else "LOD1" if "_LOD1" in key else "Main"
            rows.append(
                dict(tier=tier, mesh=key, sha256=r["output_sha256"], side=side, edge=sign * edge, **row)
            )
    return rows


def export(models):
    yield FIELDS
    for model in sorted(models, key=lambda r: (r["p"], r["asset"])):
        if model["kind"] != "building":
            continue
        for data in model["plot"]["edges"]:
            along = "Z" if data["side"] in ("X_min", "X_max") else "X"
            for x, y in data["spans"]:
                yield [
                    model["p"],
                    model["asset"],
                    data["tier"],
                    data["mesh"],
                    data["sha256"],
                    data["side"],
                    data["edge"],
                    data["maximum"],
                    data["low"],
                    data["high"],
                    along,
                    x,
                    y,
                    *model["plot"]["allTiers"]["centered"],
                    "untested",
                ]
