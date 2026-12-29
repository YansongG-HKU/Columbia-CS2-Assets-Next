"""Mitchell Tower. Preserve the lancets, paired belfry lights and stepped piers."""

import numpy as np
from PIL import Image

from architecture import Features
from cutouts import quad
from lod import component_ids
from pack import require
from panels import Panel

SCALE = 0.5
UNCHANGED = ()
TRANSPOSED = ("four", "two", "low", "middle", "high", "base", "shaft", "pier")
# Chart coordinates in pixels, before transposition. 16 px between islands.
LAYOUT = {
    "belfry": (8, 520, 488, 678),
    "four": (8, 944, 553, 966),
    "two": (8, 982, 553, 1004),
    "wall": (520, 8, 760, 998),
    "base": (8, 776, 488, 786),
    "shaft": (8, 802, 488, 812),
    "pier": (8, 828, 488, 838),
    "low": (8, 854, 608, 864),
    "middle": (8, 880, 580, 890),
    "high": (8, 906, 555, 916),
    "ledge": (8, 694, 294, 980),
    "foot": (310, 694, 430, 814),
    "head": (310, 830, 492, 1012),
    "belt": (776, 632, 988, 844),
}
COUNTS = {
    "belfry": 4,
    "four": 10,
    "two": 20,
    "wall": 3,
    "base": 4,
    "shaft": 4,
    "pier": 4,
    "low": 12,
    "middle": 12,
    "high": 12,
    "ledge": 1,
    "foot": 1,
    "head": 1,
    "belt": 1,
}
CENTER = np.array([17.7075, 0.0, -35.0])
TIERS = (
    ("base", "low", "foot", 0.0, 4.0, 1.0, 0.40),
    ("shaft", "middle", "ledge", 4.0, 21.976, 0.72, 0.345),
    ("pier", "high", "head", 21.976, 32.8, 0.47, 0.285),
)
UP = np.array([0, 1, 0])


def sheets(mesh):
    # Sample the actual openings in the donor mesh in local facade coordinates.
    q = mesh.position - CENTER
    x = (np.arange(240) + 0.5) / 24.0 - 5
    y = (np.arange(990)[:, None] + 0.5) / 30

    def crown(depth, axis, c):
        a = q[(np.abs(q[:, 2] - depth) < 0.00005) & (np.abs(q[:, 0] - c) < axis + 0.001)]
        a = np.unique(a[:, [0, 1]].round(4), axis=0)
        a = a[a[:, 1] > a[:, 1].min() + 0.01]
        return np.interp(x, a[:, 0] - c, a[:, 1])

    apex = crown(4.514, 0.625, 0)
    require(abs(apex.max() - 17.3) < 0.01, "Lancet lost")
    hole = (y >= 13.2) & (y < apex) & (np.abs(x) <= 0.625)
    x = (np.arange(480) + 0.5) / 75.0 - 3.2
    y = (np.arange(158)[:, None] + 0.5) * 7.8 / 158.0 + 21.5
    dots = np.zeros((158, 480), np.uint8)
    for offset in [-2.3, 2.3]:
        a = q[(np.abs(q[:, 2] - 5.04) < 0.00005) & (np.abs(q[:, 0] - offset) < 0.901) & (q[:, 1] > 28.0)]
        a = np.unique(a[:, [0, 1]].round(4), axis=0)
        require(len(a) >= 11, "Belfry opening lost")
        upper = np.interp(x, a[:, 0], a[:, 1])
        dots[(y >= 21.5) & (y < upper) & (np.abs(x - offset) < 0.9)] = 1
        for level in (22.2, 23.7, 25.2, 26.7):
            dots[(y >= level) & (y < level + 0.15) & (np.abs(x - offset) < 0.875)] = 2
    answer = {
        "wall": (None, None, np.where(hole, 0, 255).astype(np.uint8)),
        "belfry": (dots, None, np.where(dots != 0, 255, 0).astype(np.uint8)),
    }
    u = np.abs(((np.arange(480) + 0.5) / 50 - 4.8 + 2.2) % 4.4 - 2.2)
    z = np.abs((np.arange(545) + 0.5) / 50.0 - 5.45)
    for key, starts in [("four", (3.87, 5.23)), ("two", (4.55,))]:
        merlons = np.any([np.abs(z - at) < 0.22 for at in starts], axis=0)
        answer[key] = (None, None, np.tile(np.where(merlons, 255, 0).astype(np.uint8), (22, 1)))
    for k, side, cap, y0, y1, d, radius in TIERS:
        facing = np.where(u <= radius + 0.009, 255, 0).astype(np.uint8)
        answer[k] = (None, None, np.tile(facing, (10, 1)))
        _, _, end, _ = LAYOUT[side]
        line = np.abs((np.arange(end - 8) + 0.5) / 50.0 - 5.0 - d)
        answer[side] = (None, None, np.tile(np.where(line >= 4.99, 255, 0).astype(np.uint8), (10, 1)))
        _, start, _, end = LAYOUT[cap]
        line = np.abs(((np.arange(end - start) + 0.5) * 2 / (end - start) - 1) * (5.0 + d))
        stops = np.minimum(line, np.abs(line - 4.4)) < radius + (5.0 + d) / (end - start) - 1.0e-7
        layer = stops[:, None] & (line[None, :] >= 4.96)
        answer[cap] = (None, None, np.where(layer | layer.T, 255, 0).astype(np.uint8))
    edge = np.abs(np.arange(212) + 0.5 - 106)
    belt = (edge[:, None] < 100) & (edge[None, :] >= 101)
    answer["belt"] = (None, None, np.where(belt | belt.T, 255, 0).astype(np.uint8))
    return answer


def paint(src, masks, role):
    require(src.size == (512, 512), "Tower resolution changed")
    old = np.asarray(src)[::-1]
    out = np.pad(old, ((0, 512), (0, 512), (0, 0)), mode="edge")
    tile = old[4:251, 4:124]
    for key, (ink, _, alpha) in masks.items():
        x, y, r, t = LAYOUT[key]
        h, w = alpha.shape
        part = np.tile(tile, ((h - 1) // len(tile) + 1, (w - 1) // tile.shape[1] + 1, 1))[:h, :w].copy()
        if ink is not None:
            part[ink == 1] = old[448, 64]
            part[ink == 2] = old[304, 64]
        if role == "BaseColor":
            part[:, :, 3] = alpha
        if role == "Normal":
            part[:, :, :3] = [128, 128, 255]
        dst = out.transpose(1, 0, 2) if key in TRANSPOSED else out
        dst[y - 8 : t + 8, x - 8 : r + 8] = np.pad(part, ((8, 8), (8, 8), (0, 0)), mode="edge")
    require(np.array_equal(out[:512, :512], old), "Modified donor atlas")
    return Image.fromarray(out[::-1])


def build_parts(mesh, plan, masks):
    g = component_ids(mesh)
    b = Features(mesh)
    xyz = b.xyz
    n = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    keep = (np.isin(g, [6, 56, 57, 88]) & (n[:, 1] > 0)) | (
        np.isin(g, [13, 14, 78, 79]) & (np.abs(n[:, 1]) < 0.1)
    )
    keep |= np.isin(g, [11, 12, 76, 77]) & (n[:, 1] > -0.1)
    require(keep.sum() == 184, "Tower cap layout " + str(keep.sum()))
    panes = {}

    def uv(x, y, u, v):
        return np.array([[x, y], [u, y], [u, v], [x, v]]) / 1024.0

    stone = uv(4, 4, 85, 244)
    trim = uv(4, 260, 32, 316)
    glass = uv(56, 435, 71, 458)

    def sheet(points, normal, chart=stone):
        if isinstance(chart, str):
            p = Panel(*LAYOUT[chart], (), chart in TRANSPOSED, pixels=masks[chart][2].tobytes())
            panes[p] = panes.get(p, 0) + 1
            chart = p.uv()
        a, b0, _, d = np.array(points)
        quad(b, points, chart, np.dot(np.cross(b0 - a, d - a), normal) < 0)

    def roof(x, z, y, r, chart):
        sheet([[x - r, y, z - r], [x + r, y, z - r], [x + r, y, z + r], [x - r, y, z + r]], UP, chart)

    roof(CENTER[0], CENTER[2], 32.9, 5, uv(386, 386, 454, 418))
    roof(CENTER[0], CENTER[2], 32.62, 5.30, "belt")
    for k, sidekey, cap, y, h, d, radius in TIERS:
        roof(CENTER[0], CENTER[2], h, 5 + d, cap)
    for axis in ([0, 0, 1], [0, 0, -1], [1, 0, 0], [-1, 0, 0]):
        f = np.array(axis)
        a = np.cross(UP, f)

        def p(u, h, d):
            return CENTER + a * u + UP * h + f * (5 + d)

        def row(u, w, h, top, d, e, direction, chart):
            sheet([p(u, h, d), p(w, h, d), p(w, top, e), p(u, top, e)], direction, chart)

        def side(a0, a1, y0, y1, d, e, normal, chart):
            sheet([p(a0, y0, d), p(a0, y0, e), p(a1, y1, e), p(a1, y1, d)], normal, chart)

        # Pair opposite turrets on a common atlas strip. The sixteen
        # merlons have vertical faces and individual tops after clipping.
        for depth, key in [(3.87, "two"), (4.55, "four"), (5.23, "two")]:
            left = depth - 5 - 0.22
            right = depth - 5 + 0.22
            for d in [left, right]:
                row(-5.45, 5.45, 37.65, 38.34, d, d, f * (d - depth + 5), key)
            if axis[2]:
                row(-5.45, 5.45, 38.34, 38.34, left, right, UP, key)
        row(-4.3, 4.3, 33, 32.9, 0, -0.7, UP, trim)
        # Belfry spires seated on the coping.
        for i in range(8):
            angle = np.asarray([i, i + 1]) * np.pi / 4
            x = np.cos(angle) * 0.44
            z = np.sin(angle) * 0.44 + 0.1
            sheet(
                [p(x[0], 33.84, z[0]), p(x[1], 33.84, z[1]), p(x[1], 36.45, z[1]), p(x[0], 36.45, z[0])],
                a * x.mean() + f * (z.mean() - 0.1),
                trim,
            )
        hole = axis[0] != -1
        row(-5, 5, -0.000013, 33.0, 0.0, 0.0, f, "wall" if hole else uv(4, 4, 124, 244))
        row(-3.2, 3.2, 21.5, 29.3, 0.04, 0.04, f, "belfry")
        if hole:
            row(-0.64, 0.64, 13.18, 17.32, -0.486, -0.486, f, glass)
            row(-0.64, 0.64, 13.2, 13.2, 0.0, -0.49, UP, stone)
            row(-0.64, 0.64, 17.3, 17.3, 0.0, -0.49, -UP, stone)
            for j in (-1, 1):
                side(j * 0.625, j * 0.625, 13.2, 17.3, 0.0, -0.49, -j * a, stone)
        for lo, hi, d, e in [(32.38, 32.62, 0.30, 0.06), (33.0, 33.84, 0.15, -0.27)]:
            row(-5, 5, lo, hi, d, d, f, trim)
            if lo == 33.0:
                row(-5, 5, hi, hi, d, e, UP, trim)
                row(-5, 5, lo, hi, e, e, -f, trim)
        for k, sidekey, cap, y, h, d, radius in TIERS:
            row(-4.8, 4.8, y, h, d, d, f, k)
            if axis[0] + axis[2] > 0:
                for x in (-4.4, 0.0, 4.4):
                    for j in (-1, 1):
                        u = x + j * radius
                        side(u, u, y, h, -10 - d, d, j * a, sidekey)
    return keep, np.array(b.faces), np.array(b.charts), panes, None


def exterior_reference(mesh, path):
    """Swap only the four floating slabs for their high-detail merlons.

    Source geometry here is used solely for the raster test. Never include
    these extra faces in the exported LOD2 or count them as retained faces.
    """
    from dataclasses import replace
    from geometry import read_mesh
    from pack import sha

    raw = path.read_bytes()
    require(
        sha(raw) == "630f4a86471c47ed2cc451807f08342a922bd371bc4f30232fa978e521e3b498",
        "Unreviewed turret geometry",
    )
    main = read_mesh(raw)
    donor = main.position[main.indices[main.triangles()]]
    mask = (
        (donor[:, :, 1].max(1) > 37.66)
        & (np.abs(donor[:, :, 0].mean(1) - 17.7075) > 3)
        & (np.abs(donor[:, :, 2].mean(1) + 35) > 3)
    )
    old = mesh.position[mesh.indices.reshape(-1, 3)]
    floating = np.isin(component_ids(mesh), [16, 18, 80, 81])
    require(
        mask.sum() == 160
        and floating.sum() == 8
        and np.allclose(old[floating, :, 1], 38.3, rtol=0, atol=0.00003),
        "Different ornament source",
    )
    triangles = np.vstack([old[~floating], donor[mask]])
    return replace(
        mesh,
        position=triangles.reshape(-1, 3),
        indices=np.arange(triangles.size // 3),
        sizes=np.full(len(triangles), 3),
        normal=None,
        uv=None,
    )
