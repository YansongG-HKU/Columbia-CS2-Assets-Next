"""Fit rail panels to measured post rows. All original UV islands are protected.

The long L/T rails and the sloped ramp have different spacing, post sections
and map consumers. Sample the original steel on all five PBR maps. Only use
the empty rows between swatches. Alpha coverage here is a base-level test,
not a prediction of the game's mip selection, alpha preservation or shadows.
"""

from collections import Counter

import numpy as np
from PIL import Image
from lod import component_ids
from panels import Panel, expand
from pack import require


L = "SkybridgeL12x10_CornerJunction"
T = "SkybridgeT24x10_CornerJunction"
R = "NA_SkybridgeFoldedRamp_14m"

LAMP = "NA_FoldedRampPendantLamp"
SLOTS = {
    "junction": (28, 24, 18, 14, 11),
    "ramp": ("slope", "slope_thin", "landing", "landing_thin", "end", "end_thin"),
}
PREFIX = "post_rows_"


def rows(m, k):
    labels = component_ids(m)
    xy = m.position[m.indices.reshape(-1, 3)]
    ids = []
    boxes = []
    for j in np.unique(labels):
        vertices = xy[labels == j]
        lo, hi = vertices.min((0, 1)), vertices.max((0, 1))
        d = hi - lo
        if 0.75 < d[1] < 1.2 and max(d[0], d[2]) < 0.095:
            ids.append(j)
            boxes.append((lo, hi))
    ids = np.array(ids)
    bounds = np.round(np.array(boxes), 5)
    centre = bounds.mean(1).round(5)
    x, y, z = centre.T
    if k == R:
        groups = []
        for line in (0.48, -0.48, 4.3, -4.3):
            groups.append((0, (z == line) & (x <= 3.00001)))
            if abs(line) > 4.0:
                groups.append((0, (z == line) & (x > 3.00001)))
        groups.append((2, (x == 7.1) & (abs(z) < 4.29)))
    else:
        groups = []
        for axis, line in [(0, 2.02), (0, 2.25), (0, -2.02), (2, -2.02), (2, 2.02)]:
            mask = centre[:, 2 - axis] == line
            if not mask.any():
                continue
            if k == T and axis == 0 and line != 2.25:
                groups.extend([(axis, mask & (x < 0)), (axis, mask & (x > 0))])
            else:
                groups.append((axis, mask))
    counts = sorted(int(mask.sum()) for axis, mask in groups)
    require(
        counts == {R: [12, 12, 30, 37, 37, 37, 37], L: [14, 18, 24, 28], T: [11, 14, 14, 18, 18, 18, 18]}[k],
        counts,
    )
    require(np.stack([g for _, g in groups]).sum(0).max() == 1, k)
    for axis, mask in groups:
        yield axis, ids[mask], bounds[mask]


def chart(n):
    if n in (28, 24, 18, 14, 11):
        step = 16 if n == 11 else 17
        b = 262 + 47 * (28, 24, 18, 14, 11).index(n)
        line = np.zeros((30, step * (n - 1) + 3), np.uint8)
        line[:, np.arange(line.shape[1]) % step < 3] = 255
        left = 12
        return Panel(left, b, left + line.shape[1], b + len(line), (), pixels=line.tobytes(), size=512)
    # Repeat groups use one integral chart per pitch. Preserve both sizes of post.
    slot, pitch, width, count = {
        "slope": (0, 56, 4, 9),
        "slope_thin": (1, 30, 3, 14),
        "landing": (2, 57, 5, 4),
        "landing_thin": (3, 30, 3, 8),
        "end": (4, 82, 6, 6),
        "end_thin": (5, 20, 2, 24),
    }[n]
    b = 222 + slot * 13
    pos = np.arange(count) * pitch
    if n == "landing_thin":
        pos += np.arange(count) // 2 * pitch
    line = np.zeros((6, pos[-1] + width), np.uint8)
    for u in pos:
        line[:, u : u + width] = 255
    if n == "slope":
        line = line[:, width // 2 :].copy()
    return Panel(16, b, 16 + line.shape[1], b + len(line), (), pixels=line.tobytes(), size=512)


def split_row(axis, box):
    n = len(box)
    for small in [False, True] if n in (37, 12, 30) else [False]:
        selected = ((box[:, 1, 1] - box[:, 0, 1]) < 1.05) == small if n in (37, 12, 30) else np.ones(n, bool)
        group = box[selected]
        group = group[np.argsort(group[:, 0, axis])]
        name = {37: "slope", 12: "landing", 30: "end"}.get(n, n)
        for part in np.array_split(group, 2 if small and n == 37 else 1):
            left, right = part[:, 0, axis].min(), part[:, 1, axis].max()
            slope = (0.05 if box[:, :, 2 - axis].mean() > 0 else -0.05) if n == 37 else 0.0
            low = part[0, 0, 1] + slope * (np.array([left, right]) - part[0, :, axis].mean())
            if n == 37 and not small:
                low += slope * 0.0225
            high = low + part[0, 1, 1] - part[0, 0, 1]
            yield (
                name + "_thin" if small else name,
                left,
                right,
                low,
                high,
                float(np.ptp(part[0, :, 2 - axis])) * 0.5,
            )


def layers(stem):
    if stem in (L + "_LOD1", T + "_LOD1"):
        return (1.0,)
    if stem in (L + "_LOD2", T + "_LOD2"):
        return (1.0, 0.05, -0.96)
    if stem == R + "_LOD2":
        return (1.0, -0.98)
    return ()


def sheets(m, stem):
    k = stem[:-5]
    depths = layers(stem)
    faces = []
    tex = []
    usage = Counter()
    processed = np.zeros(len(m.sizes), bool)
    returns = np.zeros(len(m.sizes), bool)
    g = component_ids(m)
    q = m.position[m.indices.reshape(-1, 3)]
    for axis, ids, box in rows(m, k):
        part = np.isin(g, ids)
        processed |= part
        returns |= part & (np.ptp(q[:, :, axis], 1) < 0.00001)
        fixed = box[:, :, 2 - axis].mean()
        for name, left, right, low, high, extent in split_row(axis, box):
            uv = chart(name)
            for sign in (-1, 1):
                for shift in depths:
                    offset = extent * shift
                    points = np.empty((4, 3))
                    points[:, axis] = [left, right, right, left]
                    points[:, 1] = [low[0], low[1], high[1], high[0]]
                    points[:, 2 - axis] = fixed + sign * offset
                    usage[uv] += 1
                    for f in ([0, 1, 2], [0, 2, 3]):
                        if (sign < 0) ^ (axis == 2):
                            f = f[::-1]
                        faces.append(points[f])
                        tex.append(uv.uv()[f])
    return processed, returns, np.array(faces), np.array(tex), usage


def chart_group(asset):
    if asset in (L, T):
        return "junction"
    if asset in (R, LAMP):
        return "ramp"


def protected(uv, group):
    rows = uv.reshape(-1, 3, 2)[:, :, 1] * 512
    if group == "junction":
        return bool((rows <= 237.001).all())
    return bool(((rows.max(1) < 210.01) | (rows.min(1) > 301.99)).all())


def paint(image, role, group):
    require(image.size == (512, 512), "Railing map resolution")
    if role == "BaseColor":
        image = image.convert("RGBA")
        require(image.getchannel("A").getextrema() == (255, 255), "Existing transparency")
    data = np.array(image)
    rgb = data[::-1]
    used = np.zeros((512, 512), bool)
    junction = group == "junction"
    donor = rgb[63 if junction else 384, 447].copy()
    if role == "Emissive":
        require(not donor[:3].any(), "Unexpected emissive railing")
    pad = 8 if junction else 3
    for key in SLOTS[group]:
        panel = chart(key)
        x, y, u, v = panel.region()
        box = np.s_[y - pad : v + pad, x - pad : u + pad]
        require(y - pad >= 246 if junction else y - pad >= 216 and v + pad <= 296, "Insufficient UV margin")
        require(not used[box].any(), "Overlapping charts")
        used[box] = True
        rgb[box] = donor
        if role == "BaseColor":
            rgb[box][:, :, 3] = np.pad(panel.alpha(), pad, mode="edge")
    require(np.array_equal(data[~used[::-1]], np.asarray(image)[~used[::-1]]), "Protected texture changed")
    return Image.fromarray(data)


def usage(stem):
    k = stem[:-5]
    freq = {
        L: {28: 1, 24: 1, 14: 1, 18: 1},
        T: {18: 4, 11: 1, 14: 2},
        R: {"slope": 4, "slope_thin": 8, "landing": 2, "landing_thin": 2, "end": 1, "end_thin": 1},
    }
    return {chart(n): count * 2 * len(layers(stem)) for n, count in freq[k].items()}


def displayed(mesh, action, image):
    group = action.removeprefix(PREFIX)
    stem = mesh.info["mesh"]
    if not layers(stem):
        require(protected(mesh.uv, group), "Existing consumer overlaps post charts")
        return mesh
    require(chart_group(stem[:-5]) == group, "Wrong post chart")
    return expand(mesh, image, usage(stem))
