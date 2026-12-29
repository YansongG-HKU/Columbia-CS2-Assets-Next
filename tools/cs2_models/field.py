"""Franklin Field. Simplify the stands, preserve openings and project the track."""

from dataclasses import replace
import cv2
import numpy as np
from PIL import Image

from architecture import Features
from cutouts import PILLARS, quad, finish_texture
from lod import component_ids
from pack import require
from textures import png_profile


def ground(tri):
    return np.stack(
        (0.245 - tri[..., 2] * (476 / 137 / 1024), 0.52 + tri[..., 0] * (984 / 208 / 1024)), axis=-1
    )


def rails(b, g):
    # Straight stands have 42 repeated brick posts each. Use several sheets
    # through their thickness to reduce disappearance at grazing angles.
    starts = [0, 42, 44, 46, 49, 52, 55, 58, 61, 63, 105]
    ymax = b.xyz[g < 105][:, :, 1].max()
    for first, end in zip(starts, starts[1:]):
        count = end - first
        center = b.xyz[g == first].mean((0, 1))
        delta = (b.xyz[g == end - 1].mean((0, 1)) - center) / (count - 1)
        delta[1] = 0.0
        offset = np.cross(delta / np.linalg.norm(delta), [0, 1, 0]) * 0.35
        base = center - 0.5 * PILLARS.width / PILLARS.period * delta
        base[1] = b.xyz[g == first][:, :, 1].min()
        y = np.array([0.0, ymax - base[1], 0.0])
        along = delta * (count - 1 + PILLARS.width / PILLARS.period)
        uv = PILLARS.chart(count)
        for reverse in [False, True]:
            if reverse and first in (44, 49, 55, 61):
                continue
            for shift in [1.0, 0.01, -0.98] if count == 42 else [1.0]:
                a = base + (-1 if reverse else 1) * offset * shift
                quad(b, [a, a + along, a + along + y, a + y], uv, reverse)


def stadium(mesh, plan):
    b = Features(mesh)
    g = component_ids(mesh)
    x = b.xyz
    require(len(x) == 4822 and g.max() == 145 and (g < 105).sum() == 1260, "Different stadium sectors")
    keep = (g >= 117) & (g <= 143) & (g != 140) & (g != 141)
    for start, end in [(2236, 2324), (2500, 2512), (1788, 1796), (4818, 4822), (4468, 4470), (4812, 4814)]:
        keep[start:end] = True
    keep |= g == 108

    def ring(start, y):
        segments = []
        for j in range(44):
            q = x[start + 2 * j : start + 2 * j + 2].reshape(-1, 3)
            pts = np.unique(q[np.isclose(q[:, 1], y, atol=0.0001, rtol=0)], axis=0)
            require(len(pts) == 2, "Section endpoint count")
            segments.append(set(map(tuple, pts)))
        mid = [next(iter(a & d)) for a, d in zip(segments, segments[1:])]
        return np.asarray(
            [next(iter(segments[0] - segments[1])), *mid, next(iter(segments[-1] - segments[-2]))]
        )

    def sweep(low, high, chart, reverse=False):
        stations = [0, *range(14, 31), 44]
        for i, j in zip(stations, stations[1:]):
            a, d, c, e = low[i], high[i], high[j], low[j]
            if chart == 2324:
                a, d, c, e = d, c, e, a
            for tri in ([a, d, c], [a, c, e]):
                b.add(tri[::-1] if reverse else tri, chart)

    # Connect the exact end sections of each straight stand. Retain all
    # sixteen radial spans on the bend, with fewer rows within each span.
    bottom = ring(1700, 0.65)
    front = ring(1260, 2.4)
    lower = ring(1436, 7.0)
    gallery = ring(2412, 14.7)
    upper = ring(1796, 16.35)
    cornice = ring(2236, 25.12)
    plinth = ring(2236, -0.53)
    sweep(bottom, front, 1700)
    sweep(front, lower, 1260)
    sweep(lower, gallery, 4466)
    sweep(gallery, upper, 2412)
    sweep(upper, cornice, 1796)
    sweep(plinth, gallery, 2324)
    edge = ring(1524, 0.65)
    sweep(edge, lower, 1524, True)
    sweep(bottom, edge, 1612, True)
    for offset, num in ((0, 7), (7, 6), (30, 7), (41, 3)):
        p = 2236 + offset * 2
        q = p + 2 * num - 2
        require(np.allclose(b.uv[p : q + 1 : 2], b.uv[p], atol=0.00001), "Arch palette drift")
        a, e, c, d = x[p, 0], x[q, 1], x[q, 2], x[p + 1, 1]
        require(abs(d[1] - c[1]) < 0.0001 and abs(a[0] - d[0]) < 0.0001, "Wall span")
        keep[p : q + 2] = False
        quad(
            b,
            [a, e, c, d],
            np.array([[550, 320], [550 + 42 * num, 320], [550 + 42 * num, 404], [550, 404]]) / 1024,
        )
    for i in (140, 141):
        # Western steps. Retain a short top landing and slope to first rise.
        pts = x[g == i]
        lo, hi = pts.min((0, 1)), pts.max((0, 1))
        profile = np.array(
            [[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [hi[0] - 0.78, hi[1]], [lo[0], 0.55]]
        )
        low = np.column_stack([profile, np.full(len(profile), lo[2])])
        high = low.copy()
        high[:, 2] = hi[2]
        for j in range(5):
            k = (j + 1) % 5
            b.add([low[j], low[k], high[k]], 3932)
            b.add([low[j], high[k], high[j]], 3932)
        for j in (1, 2, 3):
            b.add([high[0], high[j], high[j + 1]], 3932)
            b.add([low[0], low[j + 1], low[j]], 3932)
    rim = x[4018:4466:8, 1][np.r_[0:10, 19:38, 47:56]].copy()
    rim[:, 1] = 0.013
    rim[rim[:, 0] > 28, 2] *= 1.002
    centre = rim.mean(0)
    for i, a in enumerate(rim):
        c = rim[(i + 1) % len(rim)]
        tri = np.array([centre, a, c])
        b.add(tri, ground(tri))
        if max(a[0], c[0]) < -60:
            low = np.array([0.0, -0.14, 0.0])
            b.add([a + low, c + low, c], 4018)
            b.add([a + low, c, a], 4018)
    n = int(keep.sum())
    require(len(plan) == n + len(b.faces) and int(plan.sum()) == 452, "Unexpected field coverage")
    keep[keep] = plan[:n]
    b.faces = [f for f, v in zip(b.faces, plan[n:]) if v]
    b.charts = [f for f, v in zip(b.charts, plan[n:]) if v]
    # Preserve pitch corners and height. Remap into the composite ground chart.
    require(keep[g == 108].all(), "Missing pitch")
    keep[g == 108] = False
    for tri in x[g == 108]:
        b.add(tri, ground(tri))
    rails(b, g)
    return g >= 105, b.complete(keep, posts=105, bend_spans=16, arch_tiles=23, step_ramps=2)


def bake(mesh, maps, targets, root, dest, protected):
    from projection import project_atlas, decode, encode

    ids = mesh.triangles().ravel()
    tri = replace(
        mesh,
        indices=mesh.indices[ids],
        uv=mesh.uv[ids],
        normal=mesh.normal[ids],
        sizes=np.full(len(ids) // 3, 3, np.int32),
    )
    g = component_ids(tri)
    b = Features(tri)
    require(len(g) == 4822 and len(b.uv[g == 108]) == 2, "Ground bake layout")
    used = b.uv[(g >= 105) & ((g < 108) | (g > 116))]
    require(used[:, :, 0].min() * 1024 >= 524, "Ground island overlap")
    mask = np.zeros((1024, 1024), np.uint8)
    for t in used:
        cv2.fillConvexPoly(mask, np.rint(t * 1024).astype(np.int32), 1)
    require(not mask[308:416, 538:856].any(), "Arches overlap retained charts")
    require(np.allclose(b.uv[2236] * 1024, [[770, 30], [878, 30], [878, 246]]), "Different arch chart")
    track = (g >= 108) & (g <= 116)
    xyz = b.xyz[track]
    screen = np.concatenate([ground(xyz) * 1024, xyz[:, :, 1:2]], axis=2)
    # Reversing -Z, X into a bottom-left image changes winding.
    coords = project_atlas(screen[:, ::-1].copy(), b.uv[track, ::-1].copy(), 512, 1024, b.uv[4018].mean(0))
    out = {}
    for role, rel in maps.items():
        src = root / rel
        require(rel not in protected and list(targets.values()).count(rel) == 1, "Shared stadium map")
        with Image.open(src) as im:
            require(not png_profile(src)["flags"] and im.size == (512, 512), src.name)
            data = np.array(im.resize((1024, 1024), Image.Resampling.NEAREST))
            if role in ("Emissive", "ControlMask", "Normal"):
                require(all(x == y for x, y in im.getextrema()), "Non-constant auxiliary map")
            else:
                require(
                    role == "MaskMap" or (role == "BaseColor" and im.getextrema()[3] == (255, 255)),
                    "Alpha-bearing source",
                )
                source = decode(np.asarray(im)[::-1], role)
                tile = cv2.resize(source[15:123, 385:439], (42, 84), interpolation=cv2.INTER_AREA)
                arch = np.tile(encode(tile, role), (1, 7, 1))
                data[::-1][308:416, 538:856] = np.pad(arch, ((12, 12), (12, 12), (0, 0)), mode="edge")
                for y in range(0, 1024, 64):
                    uv = coords[y * 4 : (y + 64) * 4] * 512 - 0.5
                    hit = cv2.remap(source, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    data[::-1][y : y + 64, :512] = encode(
                        cv2.resize(hit, (512, 64), interpolation=cv2.INTER_AREA), role
                    )
            u, v = (b.uv[5].mean(0) * 512).astype(int)
            colour = im.getpixel((int(u), 511 - int(v)))
            image = PILLARS.paint(Image.fromarray(data), role, used, colour)
            out[rel] = finish_texture(dest / rel, image, "stadium_track_arch_posts")
    return out
