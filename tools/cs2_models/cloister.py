"""Bond–Swift cloister. Keep the ten recessed arches and twelve stone finials.

UVs on the source use the left quarter of the shared limestone atlas. Only this
consumer receives the new cutouts. The courtyard and chapel keep their charts.
"""

import numpy as np
from PIL import Image

from architecture import Features
from cutouts import quad
from lod import component_ids
from pack import require
from panels import Panel

SCALE = 1.0
UNCHANGED = ("ControlMask",)
TRANSPOSED = ("arcade", "course", "tracery")
# x-y coordinates before transposition, on the 1024 px output.
LAYOUT = {
    "arcade": (8, 272, 848, 547),
    "pier": (563, 8, 771, 936),
    "course": (8, 787, 902, 859),
    "tracery": (8, 875, 848, 1015),
}
COUNTS = {"arcade": 4, "pier": 24, "course": 20}
ORIGIN = -6.765
PITCH = 3.048
EXTENT = ORIGIN + 5 * PITCH
PIERS = (3 + 4 * np.arange(6)).tolist() + (28 + 4 * np.arange(6)).tolist()


def tracery(m):
    """Sample the existing mullions, trefoils and oculi in their own 840 x 140 island."""
    from lod import raster
    from mid_details import pieces

    t, g, q, n, size, _ = pieces(m)
    bars = (n == 12) & ((abs(size[:, 1] - 2.05) < 0.001) | (abs(size[:, 1] - 1.14) < 0.001))
    pick = (n == 192) | (n == 240) | bars
    require(pick.sum() == 64 and bars.sum() == 24, "Unexpected tracery count")
    take = np.isin(g, q[pick])
    x, y, z = m.position.T
    u = (z - ORIGIN) * 168 / PITCH - 0.5
    v = (y - 0.90) * 40 - 0.5
    masks = []
    for sign in (-1, 1):
        xi = -22.505 if sign < 0 else -14.885
        faces = take & (np.abs(t[:, :, 0] - xi).max(axis=1) < 0.4)
        p = np.stack((u if sign < 0 else 839 - u, v, sign * x), axis=1)
        mask = raster(p, m.indices.reshape(-1, 3), faces, 840)[0][:140] >= 0
        masks.append(mask if sign < 0 else mask[:, ::-1])
    mask = masks[0]
    require(
        np.array_equal(mask, masks[1]) and mask.sum() == 10536 and not mask[:, 336:504].any(),
        "The passage must remain open and both sides must agree",
    )
    return (mask * 255).astype(np.uint8)


def screens(m):
    """Two inward and two outward faces respect the Main's 11 cm stone thickness."""
    b = Features(m)
    panel = Panel(*LAYOUT["tracery"], (), True, pixels=tracery(m).tobytes())
    for x, sign in [(-22.505, -1), (-14.885, 1)]:
        for offset, s in ((0.005, sign), (0.085, -sign)):
            plane = x - sign * offset
            pts = [[plane, 0.9, ORIGIN], [plane, 0.9, EXTENT], [plane, 4.4, EXTENT], [plane, 4.4, ORIGIN]]
            quad(b, pts, panel.uv(), s > 0)
    return np.array(b.faces), np.array(b.charts)


def screen_count(mesh, alpha):
    """The historical atlas is opaque on this island. Reject incomplete meshes or masks."""
    tile = alpha.T[875:1015, 8:848]
    if not np.any(tile == 0):
        require(mesh.uv[:, 0].max() < 0.84, "Missing tracery map")
        return {}
    require(np.count_nonzero(tile) == 10536 and not tile[:, 336:504].any(), "Tracery covers the passage")
    return {"tracery": 4}


def sheets(mesh):
    tris = mesh.position[mesh.indices[mesh.triangles()]]
    require(mesh.uv[:, 0].max() < 0.25, "Cloister UV allocation changed")
    # Derive the archivolt from the original, not from a generic semicircle.
    on_x = (np.abs(tris[:, :, 0] + 22.505) < 0.00005).all(1)
    section = tris[on_x].reshape(-1, 3)
    arch = np.unique(
        section[(section[:, 1] > 3.0) & (section[:, 1] < 4.5) & (section[:, 2] < -4.0)][:, [2, 1]].round(6),
        axis=0,
    )
    # The tilt of the source axes can produce sub-micrometre duplicate coordinates.
    arch = np.unique(arch.round(5), axis=0)
    require(len(arch) == 7, "Arch profile changed")
    z = (np.arange(840) % 168) * PITCH / 168 + ORIGIN
    # Only clear a texel if its whole width fits inside the opening.
    left = np.interp(z, arch[:, 0], arch[:, 1])
    right = np.interp(z + PITCH / 168, arch[:, 0], arch[:, 1])
    upper = np.minimum(left, right)
    row = np.arange(275)[:, None]
    # The middle bay is the through passage on both sides. Its threshold is
    # at 10 cm. All eight remaining openings have a 90 cm sill.
    # The existing 20 cm floor slab closes the lower half of the opening.
    start = np.where(np.arange(840) // 168 == 2, 10, 45)
    holes = (
        (row >= start[None, :])
        & (row + 1 <= upper[None, :] * 50 + 1.0e-3)
        & (z[None, :] >= ORIGIN + 0.399 - 1.0e-5)
        & (z[None, :] + PITCH / 168 <= ORIGIN + PITCH - 0.399 + 1.0e-5)
    )
    arcade = np.where(holes, 0, 255).astype(np.uint8)
    # Short end faces of each stepped buttress including its square neck.
    pier = np.zeros((928, 208), np.uint8)
    for low, high, extent in ((0.0, 1.608, 1.10), (1.608, 3.235, 0.80), (3.235, 4.77, 0.53)):
        pier[int(np.floor(low * 160)) : int(np.ceil(high * 160)), 32 : int(np.ceil((extent + 0.2) * 160))] = (
            255
        )
    pier[int(5.4 * 160) :, :64] = 255
    repeated = np.broadcast_to(np.where(np.arange(894) % 174 < 24, 255, 0).astype(np.uint8), (72, 894)).copy()
    return {"arcade": (None, None, arcade), "pier": (None, None, pier), "course": (None, None, repeated)}


def paint(src, masks, role):
    require(src.size == (1024, 1024), "Cloister source resolution")
    old = np.asarray(src.convert("RGBA") if role == "BaseColor" else src)[::-1]
    out = old.copy()
    for name, (_, _, pixels) in masks.items():
        x, y, r, t = LAYOUT[name]
        w, h = r - x, t - y
        if role == "Normal":
            piece = np.full((h, w, old.shape[2]), 255, np.uint8)
            piece[:, :, :2] = 128
        elif role == "Emissive":
            piece = np.zeros((h, w, old.shape[2]), np.uint8)
        else:
            # Repeat the actual grey stone along the run. Use the lighter
            # limestone chart on the coping and the raised finial blocks.
            tile = old[5:502, 5:250]
            if name in ("course", "tracery"):
                tile = old[518:761, 5:250]
            piece = np.tile(tile, ((h - 1) // len(tile) + 1, (w - 1) // tile.shape[1] + 1, 1))[:h, :w].copy()
            if name == "pier":
                piece[886:] = old[518 : 518 + h - 886, 6 : 6 + w]
        if role == "BaseColor":
            piece[:, :, 3] = pixels
        dst = out.transpose(1, 0, 2) if name in TRANSPOSED else out
        dst[y - 8 : t + 8, x - 8 : r + 8] = np.pad(piece, ((8, 8), (8, 8), (0, 0)), mode="edge")
    require(np.array_equal(out[:, :256], old[:, :256]), "Cloister source island drift")
    return Image.fromarray(out[::-1])


def build_parts(mesh, plan, masks):
    g = component_ids(mesh)
    b = Features(mesh)
    xyz = b.xyz
    n = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    low, high = xyz[:, :, 1].min(1).round(3), xyz[:, :, 1].max(1).round(3)
    bases = np.asarray(PIERS)
    # Floor, roof and coping. Undersides are hidden from above-ground cameras.
    floor = (g == 0) & (np.ptp(xyz[:, :, 0], axis=1) > 5)
    keep = ((floor | (g == 1)) & ((n[:, 1] > 0.99) | (np.abs(n[:, 2]) > 0.99))) | (
        np.isin(g, [2, 27]) & (n[:, 1] > -0.99)
    )
    # Preserve full-depth curved soffits, sills, diamond shafts and pyramids.
    arch = (g == 0) & (low >= 3.1) & (high <= 4.42) & (n[:, 1] < -0.01)
    sill = (g == 0) & np.isin(low, [0.1, 0.9]) & (low == high) & (n[:, 1] > 0.99)
    require(arch.sum() == 120 and sill.sum() == 20, "Unexpected soffit count")
    keep |= (
        arch
        | sill
        | (np.isin(g, bases + 2) & (np.abs(n[:, 1]) < 0.02))
        | (np.isin(g, bases + 3) & (n[:, 1] > 0))
    )
    require(np.count_nonzero(keep) == 316, "Cloister source plan " + str(keep.sum()))
    panes = {}
    stone = np.array([[0.004, 0.004], [0.0378, 0.004], [0.0378, 0.1424], [0.004, 0.1424]])

    def sheet(points, normal, key=None):
        uv = stone
        if key is not None:
            p = Panel(*LAYOUT[key], (), key in TRANSPOSED, pixels=masks[key][2].tobytes())
            panes[p] = panes.get(p, 0) + 1
            uv = p.uv()
        a, b0, _, d = np.array(points)
        quad(b, points, uv, np.dot(np.cross(b0 - a, d - a), normal) < 0)

    for x, sign in [(-22.505, -1), (-14.885, 1)]:
        inner = x - sign * 0.55
        for plane, direction in ((x, sign), (inner, -sign)):
            sheet(
                [[plane, 0, ORIGIN], [plane, 0, EXTENT], [plane, 5.5, EXTENT], [plane, 5.5, ORIGIN]],
                [direction, 0, 0],
                "arcade",
            )

        def reveal(z, y0, y1, direction):
            sheet([[x, y0, z], [inner, y0, z], [inner, y1, z], [x, y1, z]], [0, 0, direction])

        reveal(ORIGIN, 0.0, 5.5, -1)
        reveal(EXTENT, 0.0, 5.5, 1)
        sheet([[x, 5.5, ORIGIN], [inner, 5.5, ORIGIN], [inner, 5.5, EXTENT], [x, 5.5, EXTENT]], [0, 1, 0])
        for i in range(5):
            z = ORIGIN + (i + 0.5) * PITCH
            bottom = 0.1 if i == 2 else 0.9
            reveal(z - 1.125, bottom, 3.1, 1)
            reveal(z + 1.125, bottom, 3.1, -1)
        for i in range(6):
            for side in (-1, 1):
                z = ORIGIN + i * PITCH + side * 0.21
                sheet(
                    [
                        [x - sign * 0.2, 0, z],
                        [x + sign * 1.1, 0, z],
                        [x + sign * 1.1, 5.8, z],
                        [x - sign * 0.2, 5.8, z],
                    ],
                    [0, 0, side],
                    "pier",
                )

        def row(a, y, c, h, normal):
            za, zb = ORIGIN - 0.21, EXTENT + 0.21
            sheet(
                [[x + sign * a, y, za], [x + sign * a, y, zb], [x + sign * c, h, zb], [x + sign * c, h, za]],
                normal,
                "course",
            )

        for y, h, d, e in ((0, 1.608, 1.1, 0.8), (1.608, 3.235, 0.8, 0.53), (3.235, 4.77, 0.53, 0)):
            row(d, y, d, h, [sign, 0, 0])
            row(d, h, e, h, [0, 1, 0])
        row(0, 0, 0, 4.77, [-sign, 0, 0])
        for d in [-0.2, 0.2]:
            row(d, 5.4, d, 5.8, [sign * d, 0, 0])
        row(-0.2, 5.8, 0.2, 5.8, [0, 1, 0])
    return keep, np.array(b.faces), np.array(b.charts), panes, None
