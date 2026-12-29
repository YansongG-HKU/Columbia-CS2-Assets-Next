"""Harper Center. Keep 140 source triangles and rebuild 308 wall triangles and 25 clipped quads.

The two sets of crossing arches and four-sided mullions are projected from the
actual truss. The atrium glass is still a separate native shader mesh.
"""

import numpy as np
from dataclasses import replace as clone
from PIL import Image
import cv2
from pack import require
from lod import component_ids
from architecture import Features
from cutouts import quad
from panels import Panel

SCALE = 0.5
UNCHANGED = ()
TRANSPOSED = ()
COUNTS = {"base": 2, "east": 1, "top": 1, "upper": 1, "posts": 8, "cross": 4, "arch": 8}
FRAME = (18, 19, 20, 21, 22, 23, 24, 25, 32, 33, 34, 36, 37, 40, 41, 42, 43, 44, 45)
HEIGHTS = (0.05, 5.6, 10.2, 14.83, 18.35)
LAYOUT = {
    "base": (8, 520, 382, 1016),
    "east": (398, 520, 776, 1016),
    "top": (792, 520, 1016, 760),
    "upper": (792, 776, 1016, 1016),
    "posts": (520, 8, 914, 222),
    "cross": (520, 266, 914, 272),
    "arch": (520, 288, 914, 502),
}
BANDS = [(976, 284, 1016, 386), (976, 402, 1016, 496)]
# A single rectangular facade spans both storeys above the atrium.
# One vertical chart leaves two faces for the stair and frame junctions.
DOUBLE = (934, 12, 956, 501)


def walls_and_caps(mesh):
    import shapely

    b = Features(mesh)
    x = b.xyz
    g = component_ids(mesh)
    normal = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    low, high = x[:, :, 1].min(1).round(3), x[:, :, 1].max(1).round(3)

    # Align and dissolve redundant vertical subdivisions of the lower storeys.
    def walls(component, y0, y1, first):
        active = (g == component) & (low == y0) & (high == y1)
        if not active.any():
            raise ValueError("Unknown wall assembly")
        pts = x[active]
        xy = pts[:, :, [0, 2]]
        segments = []
        for u in xy:
            i = np.linalg.norm(u - u[0], axis=1).argmax()
            segments.append(np.array([u[0], u[i]]).round(4))
        merged = shapely.line_merge(shapely.union_all(shapely.linestrings(segments))).simplify(0.0004)
        for part in shapely.get_parts(merged):
            coords = shapely.get_coordinates(part)
            for a, c in zip(coords, coords[1:]):
                direction = c - a
                lengths = np.linalg.norm(direction)
                if lengths < 0.0005:
                    continue
                # Determine winding by the midpoint's nearest original segment.
                start = np.array(segments)[:, 0]
                d = np.array(segments)[:, 1] - start
                point = (a + c) / 2
                j = np.linalg.norm(
                    point
                    - (
                        start
                        + np.clip(((point - start) * d).sum(1) / ((d * d).sum(1) + 1e-12), 0, 1)[:, None] * d
                    ),
                    axis=1,
                ).argmin()
                n = normal[active][j]

                def end(q, y):
                    err = np.linalg.norm(pts[:, :, [0, 2]] - q, axis=2) + abs(pts[:, :, 1] - y)
                    p = pts.reshape(-1, 3)[err.argmin()]
                    return p if err.min() < 0.0002 else np.array([q[0], y, q[1]])

                ring = [end(a, y0), end(c, y0), end(c, y1), end(a, y1)]
                chart = (
                    np.array([[0.2695, 0.9883], [0.2773, 0.9883], [0.2773, 0.9961], [0.2695, 0.9961]])
                    if first == 472
                    else np.array([[0.004, 0.004], [0.246, 0.004], [0.246, 0.496], [0.004, 0.496]])
                )
                if first == 472 and b.uv[np.flatnonzero(active)[j]].mean(0)[0] < 0.25:
                    chart = np.array([[0.004, 0.004], [0.246, 0.004], [0.246, 0.496], [0.004, 0.496]])
                quad(b, ring, chart, np.dot(n, [-direction[1], 0.0, direction[0]]) < 0)

    walls(16, 0.05, 2.15, 472)
    walls(17, 5.6, 7.0, 472)
    walls(3, 7.0, 10.2, 512)
    walls(4, 5.6, 7.0, 472)
    walls(5, 2.15, 5.6, 274)
    walls(5, 0.05, 2.15, 472)
    # Tall blocks are stepped boxes. One unbroken pane backing below the cap.
    blocks = [2, 12, 14, 28, 29, 49, 50, 51, 52, 53, 55, 56]
    for comp in blocks:
        for y0, y1, y2 in ((10.2, 14.55, 14.83), (14.83, 18.1, 18.35)):
            index = (g == comp) & (low == y0) & (high == y1)
            if not index.any():
                continue
            require(index.sum() == 8, "Upper block changed")
            cover = (g == comp) & (low == y1) & (high == y2)
            require(cover.sum() == 8, "Cap changed")
            for k in np.flatnonzero(index):
                tri = x[k].copy()
                tri[np.abs(tri[:, 1] - y1) < 0.0001, 1] = x[cover, :, 1].max()
                b.add(tri, k)

    # Corner braces, glazed level below lintel
    def band(i, j):
        a = np.array(b.faces[i : i + 2])
        c = np.array(b.faces[j : j + 2])
        q = a.copy()
        q[:, :, 1] = np.where(a[:, :, 1] > 1, c[:, :, 1].max(), a[:, :, 1])
        b.faces[i : i + 2] = list(q)
        return {j, j + 1}

    tri = np.array(b.faces)
    y = np.column_stack((tri[:, :, 1].min(1), tri[:, :, 1].max(1))).round(3)

    def key(i):
        return tuple(np.r_[tri[i].min(0)[[0, 2]], tri[i].max(0)[[0, 2]]].round(3))

    pair = {key(i): i for i in np.flatnonzero((y[:, 0] == 2.15) & (y[:, 1] == 5.6))[::2]}
    bad = set()
    for i in np.flatnonzero((y[:, 0] == 0.05) & (y[:, 1] == 2.15))[::2]:
        if key(i) in pair:
            bad |= band(i, pair[key(i)])
        for j in (i, i + 1):
            q = b.faces[j].copy()
            q[q[:, 1] < 1, 1] = mesh.position[:, 1].min()
            b.faces[j] = q
    b.faces = [f for i, f in enumerate(b.faces) if i not in bad]
    b.charts = [f for i, f in enumerate(b.charts) if i not in bad]
    require(len(bad) == 14 and len(b.faces) == 310, "Wall profile drift")
    return np.array(b.faces), np.array(b.charts)


def features(mesh):
    tri = mesh.triangles()
    x = mesh.position[mesh.indices[tri]]
    g = component_ids(clone(mesh, indices=mesh.indices[tri].ravel()))
    y = x[:, :, 1].round(3)
    n = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    out = {}
    for code, h in zip(("base", "east", "top", "upper"), HEIGHTS[1:]):
        sub = np.all(y == h, 1) & (n[:, 1] > 0.001)
        out[code] = x[sub][:, :, [0, 2]]
    out["posts"] = x[np.isin(g, (18, 19, 20, 33, 36, 41)) & (x[:, :, 2].min(1) > -2.1)][:, :, [0, 1]]
    out["cross"] = x[(g == 36) | (g == 37)][:, :, [2, 1]] + [16.4592, 0]
    out["arch"] = np.concatenate([x[g == 24][:, :, [0, 1]], x[np.isin(g, (21, 43))][:, :, [0, 1]]])
    return out


def sheets(mesh):
    import shapely

    shapes = features(mesh)
    masks = {}
    for name, tris in shapes.items():
        mn = tris.min((0, 1))
        mx = tris.max((0, 1))
        x, y, r, t = LAYOUT[name]
        w, h = r - x, t - y
        uv = (tris - mn) / (mx - mn) * [w, h]
        poly = shapely.polygons(uv.round(3))
        valid = (shapely.area(poly) > 0.00001) & shapely.is_valid(poly)
        shape = shapely.union_all(poly[valid])
        if name not in ("posts", "arch", "cross"):
            # Round occupied roof texels outward. A centre-only test opens hairline
            # gaps at the shared edge between a horizontal slab and its wall.
            shape = shape.buffer(0.501, join_style="mitre")
        shapely.prepare(shape)
        clip = shapely.intersects_xy(shape, np.arange(w)[None, :] + 0.5, np.arange(h)[:, None] + 0.5)
        masks[name] = (mn, mx, clip.astype(np.uint8) * 255)
    return masks


def paint(src, masks, role="BaseColor"):
    base = np.array(src)[::-1]
    if role in ("ControlMask", "Emissive"):
        require(not base.any(), "Shared Harper Center shader map changed")
    if role == "BaseColor":
        require(src.mode == "RGBA", "Unexpected alpha layout")
    require(base.shape[:2] == (512, 512), "512 expected")
    data = np.zeros((1024, 1024, base.shape[2]), np.uint8)
    data[:512, :512] = base
    if role == "Normal":
        data[512:] = [128, 128, 255, 255][: data.shape[-1]]
        data[:, 512:] = [128, 128, 255, 255][: data.shape[-1]]

    def write(bounds, piece):
        x, y, r, t = bounds
        data[y - 8 : t + 8, x - 8 : r + 8] = np.pad(piece, ((8, 8), (8, 8), (0, 0)), mode="edge")

    for name, (_, _, clip) in masks.items():
        x, y, r, t = LAYOUT[name]
        h, w = clip.shape
        if role == "Normal":
            continue
        if name in ("base", "east"):
            piece = cv2.resize(base[2:254, 2:126], (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            piece = np.full((h, w, base.shape[2]), base[100, 450], np.uint8)
        if role == "BaseColor":
            piece[:, :, 3] = clip
        write(LAYOUT[name], piece)
    if role != "Normal":
        for (x, y, r, t), strip in zip(BANDS, (6, 7)):
            piece = np.full((t - y, r - x, base.shape[2]), base[504, 140], np.uint8)
            piece[-strip:] = base[100, 450]
            write((x, y, r, t), piece)
        x, y, r, t = DOUBLE
        piece = np.full((t - y, r - x, base.shape[2]), base[504, 140], np.uint8)
        for lo, hi in ((14.55, 14.83), (18.1, 18.35)):
            low, high = [round((h - 10.2) * 60) for h in (lo, hi)]
            piece[low:high] = base[100, 450]
        write(DOUBLE, piece)
    require(np.array_equal(data[:512, :512], base), "Source island altered")
    return Image.fromarray(data[::-1])


def double_wall(faces, charts):
    """Dissolve the storey seam without moving the four outside corners."""
    rows = (np.max(abs(faces[:, :, 2] + 32.0896), axis=1) < 0.0001) & (faces[:, :, 1].min(1) > 10.19)
    source = faces[rows]
    require(len(source) == 4, "Unexpected atrium facade")
    lower = source[source[:, :, 1].min(1) < 11]
    upper = source[source[:, :, 1].max(1) > 18]
    require(len(lower) == len(upper) == 2, "Atrium tiers")
    # Use the winding and connectivity of the bottom pair.
    out = lower.copy()
    x, y, r, t = DOUBLE
    pts = upper.reshape(-1, 3)
    top = pts[pts[:, 1] > 18]
    for face in out:
        for vertex in face:
            if vertex[1] > 14:
                end = top[np.argmin(abs(top[:, 0] - vertex[0]))]
                require(np.linalg.norm((end - vertex)[[0, 2]]) < 0.00001, "Offset storey")
                vertex[:] = end
    mid = source.reshape(-1, 3)
    mid = mid[abs(mid[:, 1] - 14.83) < 0.0001]
    require(len(mid) == 6 and np.ptp(out[:, :, 0]) > 27, "Missing seam")
    for vertex in mid:
        side = out[abs(out[:, :, 0] - vertex[0]) < 0.00001]
        a, b = side[side[:, 1].argmin()], side[side[:, 1].argmax()]
        point = a + (b - a) * ((vertex[1] - a[1]) / (b[1] - a[1]))
        require(np.linalg.norm(point - vertex) < 0.00001, "Nonlinear atrium edge")
    chart = np.stack([np.where(out[:, :, 0] > 0, r, x), np.where(out[:, :, 1] > 14, t, y)], axis=-1) / 1024
    return np.vstack([faces[~rows], out]), np.vstack([charts[~rows], chart])


def build_parts(mesh, k, masks):
    require(k is not None and k.sum() == 140, "Harper Center retained set")
    F, U = walls_and_caps(mesh)
    frame = np.isin(component_ids(mesh), FRAME)
    require(frame.sum() == 1104 and not k[frame].any(), "Truss coverage")
    U = U * SCALE
    for i, (lo, hi) in enumerate(((10.2, 14.83), (14.83, 18.35))):
        band = (F[:, :, 1].min(1).round(3) == lo) & (F[:, :, 1].max(1).round(3) == hi)
        xyz = F[band]
        x0, y0, x1, y1 = BANDS[i]
        delta = np.ptp(xyz, axis=1)
        horizontal = np.where((delta[:, 0] > delta[:, 2])[:, None], xyz[:, :, 0], xyz[:, :, 2])
        u = (horizontal - horizontal.min(1, keepdims=True)) / np.ptp(horizontal, axis=1, keepdims=True)
        v = xyz[:, :, 1] > (lo + hi) / 2
        U[band] = np.stack((x0 + (x1 - x0) * u, y0 + (y1 - y0) * v), axis=2) / 1024
    F, U = double_wall(F, U)
    holder = Features(mesh)
    panes = {}

    def place(name, point, reverse=False):
        lo, hi, img = masks[name]
        p = Panel(*LAYOUT[name], (), pixels=img.tobytes())
        panes[p] = panes.get(p, 0) + 1
        quad(holder, [point(*lo), point(hi[0], lo[1]), point(*hi), point(lo[0], hi[1])], p.uv(), reverse)

    for name, h in zip(("base", "base", "east", "top", "upper"), HEIGHTS):
        place(name, lambda x, z: [x, h, z], True)
    for name, coords in [("posts", (-14.6304, 14.6304)), ("arch", (-7.3152, 7.3152)), ("cross", (0.0,))]:
        for c in coords:
            for d in (-1, 1):
                p = c + d * 0.001
                place(name, lambda x, y: [x, y, p - 16.4592], d < 0)
                place(name, lambda x, y: [p, y, x - 16.4592], d > 0)
    return k, np.vstack([F, holder.faces]), np.vstack([U, holder.charts]), panes, ~frame
