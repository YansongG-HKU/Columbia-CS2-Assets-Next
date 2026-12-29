"""Geometry and texture-space profiles of two Columbia halls in metres (Y up)."""

from dataclasses import dataclass, replace
from panels import Panel
from lod import raster
import numpy as np
from pack import require
from lod import component_ids
from surfaces import normal

KENT = "NA_KentHall_8x4"
PHIL = "NA_PhilosophyHall_6x4"
DONOR = {
    KENT: "58a347563fc7afe738254b33012df4ccb60572b12cfe3312f57a5e2441ff535b",
    PHIL: "6b002909a2c523aea3221de6f3944c958bb353dea73f0405afdc324da1b6462f",
}
SOURCES = {
    KENT: "12d11ee4dd532eaa76d36f618978642de4ef3d82080b005efd8c0725b1bd2c70",
    PHIL: "e2429738e8a747cae262431f4178153bace2ae4c11357c50d77f07a53c7317c5",
}

# (old far window, native window, registration tolerance along the wall normal in metres)
WINDOWS = {
    KENT: (
        "09689e4444613fb2684734ccdd165b33652e397301f64d4bd902b4183639982f",
        "65a58063e5c4c16515cf68a888d8313b69fa8f9fc1467db3b37f3a8084f2dd40",
        0.046,
    ),
    PHIL: (
        "c3552fd08918221a3de9a56c708c33901f63812b7a3ddecff59be7448bd61531",
        "9dc29f6f2d4db1b3209c6fe28f3dc4b99d79299a0429271e7f8499a3b802d955",
        0.254,
    ),
}


def structure(mesh, key):
    """Preserve the roof, terrace, stair rails, split parapets and column positions."""
    kent = key == KENT
    g = component_ids(mesh)
    t = mesh.position[mesh.indices.reshape(-1, 3)]
    cross = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n = normal(cross)
    area = np.linalg.norm(cross, axis=1) / 2
    x, y, z = n.T
    F = []
    names = []

    def add(t0, kind):
        F.extend(t0)
        names.extend([kind] * len(t0))

    def take(ii, kind, sel=True):
        mask = np.isin(g, ii) & sel
        require(mask.any(), "Empty group " + str(ii))
        add(t[mask], kind)

    def box(lo, hi, kind, omit="d"):
        # Outward normals in metres, Y up.
        lo, hi = np.asarray(lo), np.asarray(hi)
        p = lo + (hi - lo) * np.array(
            [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1], [0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1]]
        )
        for face, corners in zip(
            "dufrbl", [(0, 1, 2, 3), (4, 7, 6, 5), (3, 2, 6, 7), (2, 1, 5, 6), (1, 0, 4, 5), (0, 3, 7, 4)]
        ):
            if face not in omit:
                add(p[np.array(corners)[[0, 1, 2, 0, 2, 3]]].reshape(2, 3, 3), kind)

    def bounds(i):
        q = t[g == i]
        return q.min((0, 1)), q.max((0, 1))

    def raised(i, j, kind):
        lo, hi = bounds(i)
        top = bounds(j)[1][1]
        box(lo, [hi[0], top, hi[2]], kind)

    podium = 3149 if kent else 2805
    roof = 519 if kent else 422
    wall = 7 if kent else 10
    stair = 3153 if kent else 2813
    take(podium, "ground", y > -0.1)
    for i in [0] + ([2288] if kent else []):
        lo, hi = bounds(i)
        margin = np.array([0.02, 0, 0.02])
        box(lo - margin, hi + margin, "stone", "df" if i != 0 else "d")
    take(1, "stone", (y > -0.1) & (z < 0.1))
    take(wall, "facade", (area > 60) & (np.abs(y) < 0.01))
    # The cornice has three depths. Keep all three fascias and the outer shelf.
    for i in [12, 210, 408, 464, 2294, 2347, 2361] if kent else [15, 158, 301, 362]:
        lo, hi = bounds(i)
        face = (
            "f" if i in (12, 15) else "b" if i in (158, 210, 2294) else "r" if i in (408, 301, 2361) else "l"
        )
        ends = "rl" if face in "fb" else "fb"
        omit = "d" + "".join(s for s in "frbl" if s != face and not (i == 2294 and s in ends))
        box(lo, hi, "trim", omit)
        a, b = bounds(i - 1)
        box(a, b, "trim", "ud" + "".join(s for s in "frbl" if s != face and not (i == 2294 and s in ends)))
        below = a.copy()
        below[1] -= 0.30
        above = b.copy()
        above[1] = a[1]
        coordinate = 2 if face in "fb" else 0
        if face in "fr":
            above[coordinate] = a[coordinate] + 0.275
        else:
            below[coordinate] = b[coordinate] - 0.275
        box(
            below,
            above,
            "trim",
            "ud" + "".join(s for s in "frbl" if s != face and not (i == 2294 and s in ends)),
        )
    a, b = bounds(wall)
    box([a[0] + 0.275, b[1] - 0.3, a[2]], [b[0] - 0.275, b[1] + 0.5, b[2]], "trim", "d")
    # Main pitched fabric and the four chimneys.
    take(roof, "roof", y > 0)
    take(roof + 1, "roof", y > 0.9)
    for i in range(roof + 2, roof + 10, 2):
        raised(i, i + 1, "chimney")
    if kent:
        take(2289, "facade", (area > 20) & (np.abs(y) < 0.1) & (z < 0.1))
        take(2289, "roof", (y > 0.99) & (area > 20.0) & (t[:, :, 1].min(1) > 23.5))
        box([-7.8, 23.0, -14.8], [7.8, 23.8, -11.0], "trim", "udb")
    # Entrance hoods and the stone surround of the rear doorway.
    take(2380 if kent else 2152, "step", (z < -0.9) | (y > 0.9))
    door = 2373 if kent else 2145
    lo, hi = bounds(door)
    box(lo, hi, "door", "udf")
    if not kent:
        take([2211, 2213, 2183, 2197], "trim", (z > 0.9) | (y > 0.9) | (np.abs(x) > 0.9))
        take([2331, 2617], "trim", (y > 0.9) | (np.abs(x) > 0.9) | (np.abs(z) > 0.9))
        for center in [-22.8, 22.8]:
            for j in [-8.45, -6.95, -3.75, -2.25]:
                box([center - 0.165, 7.3, j - 0.16], [center + 0.165, 11.6, j + 0.16], "column", "ud")
    # Terraces and the entry stair with both solid lateral rails.
    take(podium + 1, "terrace", y > -0.1)
    take([stair - 2, stair - 1], "trim", y > -0.1)
    q = t[g == stair]
    require(len(q) == (656 if kent else 944), "Stair group changed")
    rails = np.flatnonzero(g == stair)[-24:]
    add(t[rails[y[rails] > -0.1]], "stair")
    landing = (g == stair) & (np.abs(t[:, :, 0]).max(1) < 1.51) & ((y > 0.9) | (z > 0.9))
    take(stair, "stair", landing)
    front = 11.0 if kent else 10.0
    rise = 4.4 if kent else 6.4
    end = 8.78 if kent else 12.14
    for sign in (1, -1):
        # Upper edges of successive 28 cm treads define the sloping fabric.
        start, stop = sign * 1.5, sign * end
        points = np.array(
            [[start, rise, front], [start, rise, front + 3], [stop, 0.085, front + 3], [stop, 0.085, front]]
        )
        edge = points[2:4]
        floor = edge - [0, 0.085, 0]
        rim = np.vstack([edge, floor[::-1]])
        if sign < 0:
            points = points[::-1]
            rim = rim[::-1]
        add(rim[[0, 1, 2, 0, 2, 3]].reshape(-1, 3, 3), "stair")
        add(points[[0, 1, 2, 0, 2, 3]].reshape(-1, 3, 3), "stair")
    if not kent:
        for j in [-1.0, 1.0]:
            center = 4 * j
            box([center - 0.12, 6.4, 5.38], [center + 0.12, 10.32, 5.62], "lamp")
            box([center - 0.30, 10.30, 5.2], [center + 0.30, 10.65, 5.8], "lamp")
        take([2807, 2809], "garden", np.abs(y) < 0.1)
        take([2808, 2810], "garden", y > -0.1)
    for i in range(2690 if kent else 2214, 2696 if kent else 2220):
        take(i, "step", (y > 0.1) | (z > 0.1))
    if kent:
        take([2659, 2660], "entablature", (y > -0.1) & (z > -0.1) & ((g == 2660) | (y < 0.99)))
        for i in (2591, 2608, 2625, 2642):
            lo, hi = bounds(i)
            center = (lo + hi) / 2
            take(i, "column", (y > -0.1) & (z > -0.1))
            angles = np.arange(8) * np.pi / 4
            xz = np.stack((0.525 * np.cos(angles) + center[0], 0.525 * np.sin(angles) + center[2]), axis=1)
            a = np.column_stack((xz[:, 0], np.full(8, 5.36), xz[:, 1]))
            b = a + [0.0, 15.55 - 5.36, 0.0]
            for j in range(8):
                k = (j + 1) % 8
                add([[a[j], b[j], b[k]], [a[j], b[k], a[k]]], "column")
            box(
                center * ([1, 0, 1]) + [-0.81, 14.95, -0.60],
                center * ([1, 0, 1]) + [0.81, 15.55, 0.60],
                "column",
                "dub",
            )
    # Suppress fully covered internal faces. Keep wall returns and
    # column backs even where horizontal views do not reach them.
    hidden = [12, 112, 178, 202, 222, 232] if kent else [12, 36, 44, 52, 60, 68, 170, 180, 278, 288, 342, 362]
    keep = np.ones(len(F), bool)
    for i in hidden:
        keep[i : i + 2] = False
    if kent:
        # The small front flight keeps its tread at the threshold and
        # the bottom nosing. Intermediate treads are baked onto the bevel.
        keep[290:306] = False
        corner = np.array([[-3.4, 4.56, 8.0], [3.4, 4.56, 8.0], [2.8, 5.36, 6.35], [-2.8, 5.36, 6.35]])
        F[288:290] = list(corner[[0, 1, 2, 0, 2, 3]].reshape(-1, 3, 3))
        names[288:290] = ["treads"] * 2
    F, names = list(np.asarray(F)[keep]), list(np.asarray(names)[keep])
    if not kent:
        # The rear doorway contains an actual native pane. Its projecting
        # surround should frame the opening, never cover the room shader.
        visible = []
        labels = []
        for tri, material in zip(F, names):
            if material == "door" and np.allclose(tri[:, 2], -15.06, atol=0.00001, rtol=0):
                continue
            visible.append(tri)
            labels.append(material)
        require(len(F) - len(visible) == 2, "Changed rear doorway")
        F, names = visible, labels
        for left, bottom, right, top in (
            (-1.6, 0.9, 1.6, 1.5),
            (-1.6, 3.2, 1.6, 4.6),
            (-1.6, 1.5, -0.6, 3.2),
            (0.6, 1.5, 1.6, 3.2),
        ):
            corners = np.array(
                [[left, bottom, -15.06], [left, top, -15.06], [right, top, -15.06], [right, bottom, -15.06]]
            )
            add(corners[[0, 1, 2, 0, 2, 3]].reshape(2, 3, 3), "door")
    return np.asarray(F), np.asarray(names)


@dataclass(frozen=True)
class Wall:
    horizontal: tuple
    out: tuple
    u0: float
    u1: float
    depth: float
    base: float
    height: float
    lane: int
    lane_width: int
    slot: int


def walls(key):
    kent = key == KENT
    d = 31.25 if kent else 22.45
    z1 = 5.7 if kent else 3.9
    z0 = -11.0 if kent else -14.60
    base, top = (4.4, 23.0) if kent else (6.4, 26.0)
    for j in [0, 1]:
        sign = 1 - 2 * j
        yield Wall((sign, 0, 0), (0, 0, sign), -d, d, z1 if j == 0 else -z0, base, top, 8, 554, j)
        yield Wall(
            (0, 0, -sign),
            (sign, 0, 0),
            -z1 if j == 0 else z0,
            -z0 if j == 0 else z1,
            d,
            base,
            top,
            578,
            184,
            j,
        )
    if kent:
        yield Wall((-1, 0, 0), (0, 0, -1), -7.8, 7.8, 14.8, base, top, 778, 146, 0)


# Pixels per metre (horizontal, vertical) and subpixel origins.
# Align the mullions to the 3.3/3.7/4.4 m bays with independent courses
# above the podium. One pixel in either direction materially affects the
# visible window area. Only the opaque relief is re-registered, not _Win.
REGISTRATION = {
    KENT: {
        (8, 0): ((27 / 3.3, 210 / 18.6, 1 / 3, 1 / 3), (26 / 3.3, 212 / 23, 1 / 2, 2 / 3)),
        (578, 0): ((38 / 3.7, 210 / 18.6, 1 / 3, 1 / 3), (38 / 3.7, 213 / 23, 1 / 4, 1 / 3)),
        (8, 1): ((27 / 3.3, 210 / 18.6, 1 / 3, 5 / 12), (28 / 3.3, 213 / 23, 1 / 4, 1 / 3)),
        (578, 1): ((38 / 3.7, 210 / 18.6, 1 / 3, 1 / 3), (38 / 3.7, 213 / 23, 1 / 4, 1 / 3)),
        (778, 0): ((143 / 16.56, 210 / 18.6, 1 / 2, 5 / 12), (146 / 16.56, 213 / 23, 0.0, 1 / 3)),
    },
    PHIL: {
        (8, 0): ((38 / 3.3, 210 / 19.6, 1 / 2, 1 / 6), (37 / 3.3, 7.5, 11 / 12, 7 / 12)),
        (578, 0): ((41 / 4.4, 211 / 19.6, 1 / 4, 1 / 3), (39 / 4.4, 211 / 26, 3 / 4, 1 / 4)),
        (8, 1): ((39 / 3.3, 210 / 19.6, 1 / 2, 1 / 6), (39 / 3.3, 213 / 26, 1 / 2, 5 / 6)),
        (578, 1): ((41 / 4.4, 211 / 19.6, 1 / 4, 1 / 3), (39 / 4.4, 211 / 26, 3 / 4, 1 / 4)),
    },
}


def relief(key, wall, j):
    start = wall.base if j == 0 else 0.0
    sx, sy, tx, ty = REGISTRATION[key][wall.lane, wall.slot][j]
    u0, u1 = wall.u0 - 0.48, wall.u1 + 0.48
    x = wall.lane + tx
    y = 8 + (wall.slot * 2 + j) * 230 + ty
    p = Panel(x, y, x + (u1 - u0) * sx, y + (wall.height - start) * sy, ())
    a, b, c, d = p.region()
    require(c - a <= wall.lane_width and d - b <= 214, "Hall registration exceeds atlas")
    return p, start, sx, sy


def facade_maps(mesh, key):
    t = mesh.position[mesh.indices.reshape(-1, 3)]
    g = component_ids(mesh)
    kent = key == KENT
    pos = t.reshape(-1, 3)
    idx = np.arange(len(pos)).reshape(-1, 3)
    if kent:
        bodies = (g < 3149) & ~((g >= 2591) & (g <= 2660))
    else:
        bodies = (g < 2805) & ~((g >= 2220) & (g < 2233))
    for wall in walls(key):
        width, height = wall.lane_width, 214
        m = np.asarray(wall.out)
        h = np.asarray(wall.horizontal)
        d = (pos @ m).reshape(-1, 3)
        u = pos @ h
        mask = (
            bodies
            & (d.max(1) > wall.depth - 0.02)
            & (d.min(1) < wall.depth + 1.0)
            & (d.max(1) < wall.depth + 1.8)
        )
        w0, w1 = wall.u0 - 0.48, wall.u1 + 0.48
        for layer in [0, 1]:
            panel, base, sx, sy = relief(key, wall, layer)
            x, y, r, v = panel.region()
            tx, ty = panel.left - x, panel.bottom - y
            screen = np.column_stack(
                [(u - w0) * sx + tx - 0.5, (pos[:, 1] - base) * sy + ty - 0.5, d.ravel()]
            )
            own, dist = raster(screen, idx, mask, max(width, height))
            gap = dist[: v - y, : r - x] - wall.depth
            own = own[: v - y, : r - x].copy()
            sep = (np.arange(v - y)[:, None] + 0.5 - ty) / sy + base < wall.base
            if layer == 0:
                offset = 0.160
                mask2 = (gap > 0.074) & (gap < 0.234) & (~sep)
            else:
                offset = 0.331
                mask2 = (gap >= 0.234) & ((~sep) | (gap > 0.247))
            p = replace(panel, pixels=np.where(mask2, 255, 0).astype(np.uint8).tobytes())
            height_axis = np.array([[0, base, 0], [0, base, 0], [0, wall.height, 0], [0, wall.height, 0]])
            xyz = np.array([w0, w1, w1, w0])[:, None] * h + height_axis + m * (wall.depth + offset)
            yield p, xyz, own, screen
            if layer == 0 and (not kent or wall.lane == 8):
                yield p, xyz - m * 0.078, own, screen
        # Profiles of the window trim at grazing angles.
        for j in (0, 1):
            sign = 1 - 2 * j
            d0 = wall.depth - 0.018
            d1 = wall.depth + 0.85
            width = 30
            ruler = np.column_stack(
                [
                    ((d.ravel() - d0) / (d1 - d0) if j else (d1 - d.ravel()) / (d1 - d0)) * width - 0.5,
                    pos[:, 1] * height / wall.height - 0.5,
                    u * sign,
                ]
            )
            sel = mask & (d.max(1) < wall.depth + 1.0) & (d.max(1) > wall.depth + 0.05)
            own, _ = raster(ruler, idx, sel, height)
            own = own[:, :width].copy()
            coverage = own >= 0
            depth_axis = np.array([d0, d1, d1, d0]) if j else np.array([d1, d0, d0, d1])
            x = 940 + 46 * j
            y = 8 + ((wall.lane > 8) * 2 + wall.slot) * 230
            if wall.lane > 578:
                x = 778 + 46 * j
                y = 468
            p = Panel(
                x,
                y,
                x + width,
                y + height,
                (),
                False,
                pixels=np.where(coverage, 255, 0).astype(np.uint8).tobytes(),
            )
            shift = (wall.u1 if not j else wall.u0) - sign * (1.55 if kent else 2.65)
            xyz = (
                depth_axis[:, None] * m
                + np.array([[0, 0, 0], [0, 0, 0], [0, wall.height, 0], [0, wall.height, 0]])
                + h * shift
            )
            yield p, xyz, own, ruler

        # Horizontal caps of the 50 cm cornices. Use the two actual
        # courses in each elevation, including skips over the entrances.
        axes = t @ h
        length = wall.lane_width
        local = w0 + (w1 - w0) * (np.arange(length) + 0.5) / length
        for j, level in enumerate((9.55, 19.55) if kent else (11.55, 21.65)):
            caps = (np.max(np.abs(t[:, :, 1] - level), axis=1) < 0.0001) & (
                np.abs(d.max(1) - wall.depth - 0.5) < 0.0001
            )
            require(caps.any(), "Missing upper sill")
            lows, highs = axes[caps].min(1), axes[caps].max(1)
            runs = np.any((local[None, :] >= lows[:, None]) & (local[None, :] < highs[:, None]), axis=0)
            x = wall.lane
            y = 928 + 24 * (wall.slot * 2 + j)
            p = Panel(
                x,
                y,
                x + length,
                y + 8,
                (),
                False,
                pixels=np.tile(np.where(runs, 255, 0).astype(np.uint8), (8, 1)).tobytes(),
            )
            for face in [0, 1]:
                edge = np.array([w0, w1, w1, w0])[:, None] * h + m * (wall.depth + 0.50)
                if face == 0:
                    xyz = edge + np.array([[0, level - 0.20, 0]] * 2 + [[0, level, 0]] * 2)
                else:
                    xyz = edge + np.array([0, level, 0]) - np.array([0, 0, 0.50, 0.50])[:, None] * m
                yield p, xyz, None, None
