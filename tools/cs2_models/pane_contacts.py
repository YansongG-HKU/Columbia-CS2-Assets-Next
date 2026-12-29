"""Measure the interior crossing of a triangle from each of two model layers, in metres."""

import numpy as np
import shapely
from geometry import read_mesh
from pack import require, sha, check_name
from surfaces import normal
from io import StringIO
import csv
import json


def signed(corners, point, direction):
    return np.einsum("ijk,ik->ij", corners - point[:, None, :], direction)


def segment(tri, d):
    """Slice a straddling triangle by a plane. Keep endpoints exactly on shared vertices."""
    i = np.arange(len(d))
    a = d.argmin(1)
    b = d.argmax(1)
    c = 3 - a - b

    def hit(k, j):
        lo, hi = d[i, k], d[i, j]
        t = (lo / (lo - hi))[:, None]
        return tri[i, k] + (tri[i, j] - tri[i, k]) * t

    return np.stack([hit(a, b), hit(c, np.where(d[i, c] > 0, a, b))], 1)


def cuts(a, b, threshold=0.001):
    """Exclude same-plane contact, boundary hits, and crossings confined to a 1 mm band."""

    def perpendicular(tri):
        return normal(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))

    na = perpendicular(a)
    nb = perpendicular(b)
    da = signed(a, b[:, 0], nb)
    db = signed(b, a[:, 0], na)
    depth = np.minimum.reduce([da.max(1), -da.min(1), db.max(1), -db.min(1)])
    k = np.flatnonzero(depth > threshold + 1e-10)
    if not len(k):
        return k, np.empty(0), np.empty(0), np.empty((0, 2, 3))
    axis = normal(np.cross(na[k], nb[k]))
    x = segment(a[k], da[k])
    y = segment(b[k], db[k])
    base = x[:, 0]
    at = signed(x, base, axis)
    bt = signed(y, base, axis)
    lo = np.maximum(at.min(1), bt.min(1))
    hi = np.minimum(at.max(1), bt.max(1))
    line = hi - lo
    mask = line > threshold + 1e-10
    span = np.stack((lo[mask], hi[mask]), axis=1)
    endpoints = base[mask, None] + axis[mask, None] * span[:, :, None]
    return k[mask], line[mask], depth[k[mask]], endpoints


def contacts(body, win):
    # Coordinates and triangle order are those of the independently loaded FBX files.
    a = body.position[body.indices.reshape(-1, 3)]
    b = win.position[win.indices.reshape(-1, 3)]
    low = a.min(1)
    high = a.max(1)
    floor = b.min(1)
    top = b.max(1)

    def boxes(lo, hi):
        return shapely.box(lo[:, 0], lo[:, 2], hi[:, 0], hi[:, 2])

    look = shapely.STRtree(boxes(low, high))
    for k in range(0, len(b), 32):
        w, i = look.query(boxes(floor[k : k + 32], top[k : k + 32]))
        w += k
        near = (floor[w, 1] <= high[i, 1]) & (low[i, 1] <= top[w, 1])
        for part in np.split(np.flatnonzero(near), np.arange(8192, near.sum(), 8192)):
            if not len(part):
                continue
            ia = i[part]
            ib = w[part]
            keep, length, depth, xyz = cuts(a[ia], b[ib])
            for j, t, u, pt in zip(keep, length, depth, xyz, strict=True):
                yield int(ia[j]), int(ib[j]), float(t), float(u), pt.tolist()


LIMIT = 256
HEADER = [
    "project",
    "body",
    "body_sha256",
    "window_sha256",
    "pairs",
    "window_faces",
    "body_faces",
    "pairwise_length_m",
    "longest_m",
    "body_face",
    "window_face",
    "x_m",
    "y_m",
    "z_m",
    "segments_in_view",
    "segments_sha256",
]


def summary(body, window):
    """One row per windowed tier. Retain a deterministic sample for close inspection."""
    for mesh in (body, window):
        require((mesh.sizes == 3).all() and np.isfinite(mesh.position).all(), "Use triangulated Ready files")
    data = sorted(contacts(body, window), key=lambda row: (-row[2], row[0], row[1]))
    # Quantize only the drawn lines. Face indices always refer to actual Ready order.
    lines = [
        [i, j, round(length, 8), *np.rint(1e4 * np.array(points).ravel()).astype(int).tolist()]
        for i, j, length, _, points in data
    ]
    return dict(
        count=len(data),
        faces=len({r[1] for r in data}),
        walls=len({r[0] for r in data}),
        length=round(sum(row[2] for row in data), 8),
        digest=sha(json.dumps(lines, separators=(",", ":")).encode()),
        lines=lines[:LIMIT],
    )


def layers(parts):
    return next(x for x in parts if x["kind"] == "Body"), next((x for x in parts if x["kind"] == "Win"), None)


def inspect(ready, frames):
    result = {}

    def load(row):
        buf = (ready / check_name(row["name"] + ".fbx")).read_bytes()
        require(sha(buf) == row["sha256"], "Window comparison input drift")
        return read_mesh(buf)

    for tag, frame in frames.items():
        if tag.startswith("a"):
            body, win = layers(frame["meshes"])
            if win:
                result[tag] = summary(load(body), load(win))
    return result


def row(project, body, win, s):
    lines = s["lines"]
    require(
        type(s["count"]) is int
        and 0 <= s["count"] <= body["triangles"] * win["triangles"]
        and len(lines) == min(s["count"], LIMIT)
        and 0 <= s["faces"] <= min(win["triangles"], s["count"])
        and 0 <= s["walls"] <= min(body["triangles"], s["count"])
        and s["count"] <= s["walls"] * s["faces"]
        and s["length"] >= 0,
        "Inconsistent window section count",
    )
    last = float("inf")
    seen = set()
    for i, j, length, *points in lines:
        require(
            0 <= i < body["triangles"]
            and 0 <= j < win["triangles"]
            and (i, j) not in seen
            and 0.001 <= length <= last
            and len(points) == 6
            and all(type(q) is int for q in points)
            and abs(np.linalg.norm(np.subtract(points[:3], points[3:])) / 1e4 - length) < 0.00018,
            "Invalid window line",
        )
        last = length
        seen.add((i, j))
    if s["count"] <= LIMIT:
        require(
            s["digest"] == sha(json.dumps(lines, separators=(",", ":")).encode())
            and len({x[0] for x in seen}) == s["walls"]
            and len({x[1] for x in seen}) == s["faces"]
            and abs(sum(r[2] for r in lines) - s["length"]) < 0.000002,
            "Unexpected intersection lines",
        )
    witness = [""] * 6
    if lines:
        i, j, size, *v = lines[0]
        witness = [size, i, j, *[round((a + b) / 2e4, 5) for a, b in zip(v[:3], v[3:], strict=True)]]
    return [
        project,
        body["name"],
        body["sha256"],
        win["sha256"],
        s["count"],
        s["faces"],
        s["walls"],
        s["length"],
        *witness,
        len(lines),
        s["digest"],
    ]


def table(home, pages):
    """Reconstruct the CSV from the same headers the offline renderer receives."""
    from orbit_groups import descriptor

    out = StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(HEADER)
    counts = {}
    for key, meta in sorted(pages["models"].items()):
        require(meta["path"] == "spatial/" + check_name(key) + ".html", key)
        d = descriptor(home / meta["path"])
        require(d["id"] == key and d["project"] == key.split("/")[0], key)
        active = {}
        for tag in ("a0", "a1", "a2"):
            body, win = layers(d["frames"][tag]["meshes"])
            if win is not None:
                s = d["crossings"][tag]
                writer.writerow(row(d["project"], body, win, s))
                active[tag] = s["count"]
        require(active.keys() == d["crossings"].keys(), "Unexpected standalone layers")
        counts[key] = active
    return out.getvalue().encode("utf-8-sig"), counts
