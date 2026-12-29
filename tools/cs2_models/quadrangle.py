"""A common 1024 atlas for the four aligned Women's Quadrangle buildings.

Source charts occupy the 512 atlas corners. All four buildings are tested
before allocating any new texels. Native room data stays on the window mesh.
"""

from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

from architecture import Features
from cutouts import finish_texture, quad, check_views
from geometry import read_mesh, measure
from lod import component_ids
from pack import parse, require, sha
from panels import Panel, expand
from projection import project_atlas, decode, encode
from retopology import replace, verify_corners
from static_fbx import encode_fbx
from support import audit_support
from textures import png_profile

BEECHER = "BeecherHall"
FOSTER = "FosterHall"
HASHES = {
    BEECHER: "9cdbea2ea72264f1426457e3431e7b480249a39d29df70fdc2e04d18d4550cf8",
    FOSTER: "967faae1f93922bcb59f425c01d6b6f3dc80f953306d456ab96821f07fb5c22d",
    "GreenHall": "24ae379086f79118afc1aff37f3eee864ca8df55facf55850a3979015f088849",
    "KellyHall": "72ef53f8e263ca2dcaad0394b6a84ce2c59f75363e5d10e24ff1a8a3eda05c7f",
}
BASE = "batch02/BeecherHall/BeecherHall_LOD2_"
TURRETS = ((13.95, 48.8, 1.8, 0.0, 24.3, 6), (13.85, 33.5, 1.03, 5.1, 22.4, 4))


def symmetric(center, v, width, margin, opening_texels, height, intervals, transpose=False):
    scale = opening_texels / (width - 2 * margin)
    d = width * scale * 0.5
    left = center - opening_texels // 2
    holes = tuple(
        (left, v + round(y * 20), left + opening_texels, v + round(end * 20)) for y, end in intervals
    )
    return Panel(center - d, v, center + d, v + round(height * 20), holes, transpose)


def towers(j):
    _, _, r, lo, hi, count = TURRETS[j]
    rows = [(0.8 + 3.8 * i, 2.95 + 3.8 * i) for i in range(count)]
    return symmetric((643, 720)[j], 525, 2 * r * np.sin(np.pi / 8), 0.16, (40, 24)[j], hi - lo, rows)


def bays(beecher, side):
    if beecher:
        width, margin = (np.hypot(1.0, 0.608), 0.215) if side else (1.292, 0.165)
        return symmetric(
            566, 525 if side else 690, width, margin, 38 if side else 48, 7.0, [(0.45, 3.05), (3.95, 6.55)]
        )
    width, margin = (np.hypot(1.0, 0.816), 0.215) if side else (1.734, 0.165)
    return symmetric(
        903 if side else 976,
        272,
        width,
        margin,
        30 if side else 36,
        15.8,
        [(0.45 + i * 3.95, 3.05 + i * 3.95) for i in range(4)],
        True,
    )


# The recessed lower course uses narrower openings than the four above it.
WALL = Panel(
    272.125,
    528,
    515.875,
    862,
    tuple(
        (x - half, 528 + round(y * 20), x + half, 528 + round(end * 20))
        for x in (319, 394, 469)
        for half, y, end in (
            (9, 0.35, 1.2),
            (12, 2.1, 4.55),
            (12, 5.65, 8.15),
            (12, 9.25, 11.75),
            (12, 12.8, 15.5),
        )
    ),
)
DORMER = Panel(
    894 - 0.2 * 32 / 1.72,
    698 - 0.24 * 20,
    1006 + 0.2 * 32 / 1.72,
    743 + 0.20 * 20,
    tuple((u, 698, u + 32, 743) for u in (894, 934, 974)),
    True,
)
CHARTS = {
    BEECHER: {WALL: 1, bays(True, True): 4, bays(True, False): 4},
    FOSTER: {towers(0): 8, towers(1): 8, DORMER: 4, bays(False, True): 2, bays(False, False): 2},
}


def displayed(mesh, action, image):
    key = action.removeprefix("quadrangle_")
    require(key in HASHES, "Unknown quadrangle repository asset")
    return expand(mesh, image, CHARTS.get(key))


def plane_map(mesh, chart):
    # Project the actual stone courses of the broad rear wall. The default
    # stone swatch fills only holes or the fractional half-texel edge.
    tri = mesh.triangles()
    xyz = mesh.position[mesh.indices[tri]]
    same = (np.abs(xyz[:, :, 2] + 49.9) < 0.00005).all(1)
    select = same & (np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])[:, 2] > 0)
    require(select.sum() == 208, "Unexpected wall detail")
    p = xyz[select].copy()
    x, y, r, t = chart.region()
    p[:, :, :2] = (p[:, :, :2] + [2.55, 0]) * [18.75, 20] + [chart.left - x, 0.0]
    return project_atlas(p, mesh.uv[tri[select]], r - x, t - y, [0.004, 0.004])


def apply_chart(data, original, role, panel, coords, pad):
    x, y, r, t = panel.region()
    w, h = r - x, t - y
    # All panels are vertical stone. A neutral tangent normal avoids
    # reusing a tangent field after rotation/reflection of a facade.
    if role == "Normal":
        piece = np.full((h, w, original.shape[2]), 255, np.uint8)
        piece[:, :, :2] = 128
    elif coords is not None:
        tex = cv2.remap(
            decode(original, role),
            coords * 512 - 0.5,
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        piece = encode(cv2.resize(tex, (w, h), interpolation=cv2.INTER_AREA), role)
    else:
        # Repeat stone from the same authored material, with a lighter
        # limestone swatch on the dormer trim.
        swatch = original[260:375, 5:119] if panel == DORMER else original[5:251, 5:251]
        piece = np.tile(swatch, ((h - 1) // len(swatch) + 1, (w - 1) // swatch.shape[1] + 1, 1))[:h, :w]
    if role == "BaseColor":
        piece[:, :, 3] = panel.alpha()
    dest = data.transpose(1, 0, 2) if panel.transpose else data
    dest[y - pad : t + pad, x - pad : r + pad] = np.pad(piece, ((pad, pad), (pad, pad), (0, 0)), mode="edge")


@lru_cache(maxsize=1)
def vacancy(root, hashes):
    charts = np.zeros((1024, 1024), np.uint8)
    for asset, expected in hashes:
        src = root / "batch02" / asset / (asset + "_LOD2.fbx")
        raw = src.read_bytes()
        require(sha(raw) == expected, "Shared chart source revision")
        mesh = read_mesh(raw)
        if asset == BEECHER:
            projection = plane_map(mesh, WALL)
        for poly in mesh.uv[mesh.triangles()]:
            cv2.fillConvexPoly(charts, np.rint(poly * 1024).astype(np.int32), 1)
    return charts, projection


def bake(asset, maps, targets, root, dest, manifest):
    require(
        all(manifest["batch02/" + a + "/" + a + "_LOD2.fbx"] == h for a, h in HASHES.items()),
        "Incomplete quadrangle atlas inputs",
    )
    coverage, projection = vacancy(root, tuple(HASHES.items()))
    taken = coverage.copy()
    pad = 8
    panels = [c for group in CHARTS.values() for c in group]
    for c in panels:
        x, y, r, t = c.region()
        region = (taken.T if c.transpose else taken)[y - pad : t + pad, x - pad : r + pad]
        require(
            region.shape == (t - y + 2 * pad, r - x + 2 * pad) and not region.any(), "Panel island collision"
        )
        region[:] = 1
    out, sources = {}, {}
    for role, rel in maps.items():
        expected = "BakerDining_LOD2_" if role in ("ControlMask", "Emissive") else "BeecherHall_LOD2_"
        target = BASE + role + ".png"
        require(Path(rel).name == expected + role + ".png" and (target == rel or target not in manifest), rel)
        path = root / rel
        require(not png_profile(path)["flags"], str(path))
        with Image.open(path) as im:
            require(im.size == (512, 512), "Shared quadrangle atlas revision")
            original = np.array(im)[::-1]
            data = np.array(im.resize((1024, 1024), Image.Resampling.NEAREST))[::-1]
            if role in ("ControlMask", "Emissive"):
                require(not np.any(data), "Inspect nonzero shared shader input")
            else:
                if role == "BaseColor":
                    require(im.mode == "RGBA" and im.getextrema()[3][0] == 255, "Original clip mask")
                for c in panels:
                    apply_chart(data, original, role, c, projection if c == WALL else None, pad)
                y, x = np.nonzero(coverage)
                require(np.array_equal(data[y, x], original[y // 2, x // 2]), "Existing texture island drift")
            out[target] = finish_texture(dest / target, Image.fromarray(data[::-1]), "quadrangle_" + asset)
        if target != rel:
            sources[target] = rel
            targets[asset + "_LOD2_" + role + ".png"] = target
    return out, sources


DARK = np.array([[0.004, 0.785], [0.004, 0.793], [0.012, 0.793], [0.012, 0.785]])
STONE = np.array([[0.004, 0.504], [0.1982, 0.504], [0.1982, 0.586], [0.004, 0.586]])


def nearest(points, q):
    err = np.linalg.norm(points - q, axis=1)
    return points[err.argmin()] if err.min() < 0.00005 else q


def beecher(mesh):
    b, front = Features(mesh), Features(mesh)
    g = component_ids(mesh)
    wall = b.xyz[g == 65]
    require(len(wall) == 208, "Unexpected inner wall")
    lo, hi = wall.min((0, 1)), wall.max((0, 1))
    quad(front, [lo, [hi[0], lo[1], lo[2]], hi, [lo[0], hi[1], lo[2]]], WALL.uv())
    for comp, sign, base in ((13, -1, -2.55), (88, 1, 10.45)):
        pts = b.xyz[g == comp].reshape(-1, 3)
        ring = np.array(
            [
                [base, 0.0, -39.85],
                [base + sign, 0.0, -40.458],
                [base + sign, 0.0, -43.042],
                [base, 0.0, -43.65],
            ]
        )
        for j in range(3):
            a, c = ring[j : j + 2]
            width = np.linalg.norm(c - a)
            tangent = (c - a) / width
            n = np.cross(tangent, [0.0, 1.0, 0.0]) * sign

            def p(u, v, d=0.0):
                return nearest(pts, a + tangent * u - n * d + [0.0, v, 0.0])

            edges = np.linspace(0.0, width, 3 if j == 1 else 2)
            margin = 0.165 if j == 1 else 0.215
            for u, v in zip(edges, edges[1:]):
                quad(front, [p(u, 5.5), p(v, 5.5), p(v, 12.5), p(u, 12.5)], bays(True, j != 1).uv(), sign < 0)
                for t, end in [(u + margin, False), (v - margin, True)]:
                    w, h = 0.004 + 0.06152 * 0.48, 0.004 + 0.06152 * 6.1
                    quad(
                        b,
                        [p(t, 5.95), p(t, 5.95, 0.48), p(t, 12.05, 0.48), p(t, 12.05)],
                        np.array([[0.004, 0.004], [w, 0.004], [w, h], [0.004, h]]),
                        end ^ (sign < 0),
                    )
    return b, front


def octagons(b, front, g):
    for i, (cx, cz, r, low, high, count) in enumerate(TURRETS):
        points = b.xyz[np.isin(g, [307] if i else [277, 278])].reshape(-1, 3)
        low = points[:, 1].min()
        angles = np.arange(8) * (np.pi / 4)
        ring = np.column_stack([cx + r * np.cos(angles), np.full(8, low), cz + r * np.sin(angles)])
        b.cap(ring, 1362, False)
        b.cap(ring + [0, high - low, 0], 1362, True)
        for a in angles + np.pi / 8:
            normal = np.array([np.cos(a), 0.0, np.sin(a)])
            tangent = np.array([-np.sin(a), 0.0, np.cos(a)])
            distance = r * np.cos(np.pi / 8)
            half = r * np.sin(np.pi / 8)
            opening = half - 0.16

            def p(u, y, depth=0.0):
                return nearest(points, np.array([cx, y, cz]) + normal * (distance - depth) + tangent * u)

            quad(front, [p(-half, low), p(half, low), p(half, high), p(-half, high)], towers(i).uv(), True)
            quad(
                b,
                [
                    p(-opening, low, 0.48),
                    p(-opening, high, 0.48),
                    p(opening, high, 0.48),
                    p(opening, low, 0.48),
                ],
                DARK,
            )
            edge = 0.004 + 0.48 * 0.06152
            for t in [-opening, opening]:
                quad(
                    b,
                    [p(t, low), p(t, high), p(t, high, 0.48), p(t, low, 0.48)],
                    [[edge, 0.496], [edge, 0.004], [0.004, 0.004], [0.004, 0.496]],
                    t > 0,
                )


def dormers(b, front, g):
    for is_x, origin, backer in [(False, 3.04, 218), (True, 38.19, 406)]:
        outer = b.xyz[g == backer][0, 0, 0 if is_x else 2]

        def spot(u, y, d):
            q = [origin + u, y, outer + d]
            return np.array(q[::-1] if is_x else q)

        for depth in (0.115, -0.205):
            quad(
                front,
                [spot(x, y, depth) for x, y in [(0, 19.26), (6.42, 19.26), (6.42, 21.95), (0, 21.95)]],
                DORMER.uv(),
                is_x ^ (depth < 0),
            )

        def trim(x0, y0, x1, y1):
            quad(
                b,
                [spot(x0, y0, 0.115), spot(x0, y0, -0.205), spot(x1, y1, -0.205), spot(x1, y1, 0.115)],
                STONE,
                is_x,
            )

        low, high = 19.26, 21.95
        trim(0, low, 6.42, low)
        trim(6.42, low, 6.42, high)
        trim(6.42, high, 0, high)
        trim(0, high, 0, low)
        for u in (0.2, 2.35, 4.50):
            v = u + 1.72
            trim(u, 19.5, u, 21.75)
            trim(v, 21.75, v, 19.5)
            trim(u, 21.75, v, 21.75)
            trim(v, 19.5, u, 19.5)


def foster(mesh):
    b, front = Features(mesh), Features(mesh)
    g = component_ids(mesh)
    octagons(b, front, g)
    dormers(b, front, g)
    for gg in (180, 316, 317):
        pts = b.xyz[g == gg].reshape(-1, 3)
        center = (pts.min(0) + pts.max(0)) * 0.5
        angles = np.arange(4) * np.pi / 2 + np.pi / 4
        ring = np.column_stack(
            (
                center[0] + np.cos(angles) * 0.17,
                np.full(4, pts[:, 1].min()),
                center[2] + np.sin(angles) * 0.17,
            )
        )
        cap = ring + [0, pts[:, 1].max() - pts[:, 1].min(), 0]
        b.strip(ring, cap, 2167)
        b.cap(cap, 2167)
        b.cap(ring, 2167, False)
    # The oriel shares one chart across each pair of identically sized bays.
    pts = b.xyz[g == 159].reshape(-1, 3)
    ring = np.array(
        [
            [-1.83, 0.0, 33.25],
            [-2.83, 0.0, 34.066],
            [-2.83, 0.0, 35.8],
            [-2.83, 0.0, 37.534],
            [-1.83, 0.0, 38.35],
        ]
    )
    for j, (a, c) in enumerate(zip(ring, ring[1:])):
        tangent = (c - a) / np.linalg.norm(c - a)
        normal = np.cross(tangent, [0.0, 1.0, 0.0])
        margin = 0.165 if j in (1, 2) else 0.215

        def corner(base, height):
            point = base + [0.0, height, 0.0]
            if abs(point[2] - 35.8) < 0.0001:
                return nearest(pts, point + [0.0, 0.0, 0.165]) - [0.0, 0.0, 0.165]
            return nearest(pts, point)

        quad(
            front,
            [corner(a, 2.1), corner(c, 2.1), corner(c, 17.9), corner(a, 17.9)],
            bays(False, j in (0, 3)).uv(),
        )

        def rear(q, y):
            h = 2.55 if y < 3 else 17.0
            return nearest(pts, q - normal * 0.48 + [0, h, 0]) + [0, y - h, 0]

        u, v = a + tangent * margin, c - tangent * margin
        quad(b, [rear(u, 2.1), rear(u, 17.9), rear(v, 17.9), rear(v, 2.1)], DARK, True)
    return b, front


def prepare(doc, mesh, source_id, windows, stem, maps):
    asset = stem.removesuffix("_LOD2")
    require(source_id == HASHES[asset] and asset in CHARTS, "Unknown quadrangle assembly")
    b, front = (beecher if asset == BEECHER else foster)(mesh)
    plans = parse(Path(__file__).with_name("retained-faces.json").read_bytes())
    plan = plans[stem]
    n = len(mesh.sizes)
    size = n + len(b.faces)
    ids = plan["keep"]
    require(
        size == plan["candidates"] and ids == sorted(set(ids)) and 0 <= ids[0] <= ids[-1] < size,
        "Quadrangle masks",
    )
    approved = np.zeros(size, bool)
    approved[ids] = True
    select = approved[:n]
    faces = np.vstack([np.array(b.faces)[approved[n:]], front.faces])
    charts = np.vstack([np.array(b.charts)[approved[n:]], front.charts])
    replace(doc.one("Objects").one("Geometry"), mesh, select, faces, charts)
    candidate = read_mesh(encode_fbx(doc))
    verify_corners(mesh, candidate, select)
    require(
        len(candidate.sizes) <= 500 and not measure(candidate, stem)["flags"], "Invalid quadrangle geometry"
    )
    with Image.open(maps["BaseColor"]) as image:
        shown = expand(candidate, image, CHARTS[asset])
    validation = check_views(mesh, shown, windows, None)
    audits = [audit_support(shown, w, np.ones(len(shown.sizes), bool), maps, baseline=mesh) for w in windows]
    require(audits and all(a["passed"] for a in audits), "Clipped window support drift " + str(audits))
    validation["window_backing"] = audits
    return candidate, dict(
        method="quadrangle_windows",
        retained=int(select.sum()),
        added=len(faces),
        triangles=len(candidate.sizes),
        details=dict(panels=len(front.faces) // 2, virtual_triangles=len(shown.sizes)),
        validation=validation,
    )
