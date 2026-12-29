"""Opaque architectural strips and exact coverage at the 50% BaseColor cutout threshold."""

from dataclasses import dataclass, replace as clone
from pathlib import Path
import io
import cv2
import numpy as np
from PIL import Image

from architecture import Features
from pack import parse, require, sha
from lod import component_ids, CHECK
from static_fbx import encode_fbx
from geometry import read_mesh, measure
from retopology import check_exterior, verify_corners, replace, exterior, backing
from textures import write_once, png_profile

MEMORIAL = "NA_QuadMemorialTowerTrial_3x3"
FIELD = "NA_FranklinField_Trial"
SOURCES = {
    MEMORIAL: "7a7989bf0e73f7039cd94efd9dbddd59870bd3987177901c5e69274fb1f7aab6",
    FIELD: "a98c083cc0aea56ece44330f2b99a148d24f630e462a2ed45a9a4f498f94e441",
}


@dataclass(frozen=True)
class Strip:
    u: int
    v: int
    period: int
    width: int
    count: int
    height: int = 20
    pad: int = 12

    def length(self, n):
        require(1 <= n <= self.count and self.period > self.width > 0, "Strip repetition")
        return (n - 1) * self.period + self.width

    def chart(self, n):
        return (
            np.array([[0, 0], [self.length(n), 0], [self.length(n), self.height], [0, self.height]])
            + [self.u, self.v]
        ) / 1024.0

    def paint(self, image, role, uv, colour):
        left = self.u - self.pad
        right = self.u + self.length(self.count) + self.pad
        low = self.v - self.pad
        high = self.v + self.height + self.pad
        require(
            image.size == (1024, 1024) and min(left, low) > 0 and max(right, high) < 1024,
            "Unsafe strip allocation",
        )
        # Disjoint from every source triangle with padding on all four sides.
        mask = np.zeros((1024, 1024), np.uint8)
        for t in uv:
            cv2.fillConvexPoly(mask, np.rint(t * 1024).astype(np.int32), 1)
        require(not mask[low:high, left:right].any(), "Strip crosses an existing island")
        data = np.array(image.convert("RGBA") if role == "BaseColor" else image)
        region = data[::-1][low:high, left:right]
        region[:] = np.asarray(colour)[: data.shape[2]]
        if role == "BaseColor":
            x = np.arange(left, right) - self.u
            visible = (x < 0) | (x >= self.length(self.count)) | (x % self.period < self.width)
            region[:, :, 3] = np.where(visible, 255, 0)
        return Image.fromarray(data)


MERLONS = Strip(128, 982, 24, 10, 8)
PILLARS = Strip(542, 632, 10, 3, 42)


def finish_texture(dest, im, action):
    stream = io.BytesIO()
    im.save(stream, format="PNG", compress_level=6)
    write_once(dest, stream.getvalue())
    with Image.open(dest) as check:
        require(
            im.size == check.size and im.mode == check.mode and im.tobytes() == check.tobytes(),
            "Bake round trip",
        )
    profile = png_profile(dest)
    require(not profile["flags"], "Baked map flags " + str(profile["flags"]))
    return profile, [action]


def bake_atlas(asset, source, maps, targets, root, dest, protected):
    require(sha(source.read_bytes()) == SOURCES[asset], "Different LOD2, review bake")
    m = read_mesh(source.read_bytes())
    if asset == FIELD:
        from field import bake

        return bake(m, maps, targets, root, dest, protected)
    require(asset == MEMORIAL and len(m.sizes) == 1084, "Different battlement geometry")
    uv = m.uv.reshape(-1, 3, 2)
    out = {}
    for role, rel in maps.items():
        src = root / rel
        if role == "Emissive":
            with Image.open(src) as im:
                require(im.getextrema()[:3] == ((0, 0),) * 3, "No shared emissive rebake allowed")
            continue
        require(
            rel not in protected and list(targets.values()).count(rel) == 1, "Unexpected shared far atlas"
        )
        with Image.open(src) as im:
            require(not png_profile(src)["flags"], src.name)
            colour = im.getpixel((216, 440))
            if role == "Normal":
                colour = (128, 128, 255, 255)
            if role == "BaseColor":
                colour = tuple(colour[:3]) + (255,)
            image = MERLONS.paint(im, role, uv, colour)
            out[rel] = finish_texture(dest / rel, image, "merlon_strip")
    return out


def quad(b, xyz, uv, reverse=False):
    for ids in ([0, 1, 2], [0, 2, 3]):
        if reverse:
            ids = ids[::-1]
        b.add(np.asarray(xyz)[ids], np.asarray(uv)[ids])


def memorial(mesh, plan):
    b = Features(mesh)
    g = component_ids(mesh)
    core = (g < 12) | (g >= 52)
    require(len(g) == 1084 and (~core).sum() == 480, "Tower groups changed")
    for first, n in [(12, 6), (13, 6), (24, 6), (25, 6), (36, 8), (37, 8)]:
        ids = first + np.arange(n) * 2
        blocks = b.xyz[np.isin(g, ids)]
        lo, hi = blocks.min((0, 1)), blocks.max((0, 1))
        size = hi - lo
        require(np.allclose(size, [(n - 1) * 1.2 + 0.5, 0.81, 0.30], atol=0.0001, rtol=0), "Merlon spacing")
        chart = MERLONS.chart(n)
        a = lo.copy()
        a[2] = hi[2]
        d = np.array([size[0], 0.0, 0.0])
        y = np.array([0.0, size[1], 0.0])
        z = np.array([0.0, 0.0, -size[2]])
        # The two parapet faces and coping use the same cut positions.
        quad(b, [a, a + d, a + d + y, a + y], chart)
        quad(b, [a + z, a + z + d, a + z + d + y, a + z + y], chart, True)
        quad(b, [a + y, a + d + y, a + d + y + z, a + y + z], chart)
        quad(b, [a, a + y, a + y + z, a + z], MERLONS.chart(1))
        quad(b, [a + d, a + d + y, a + d + y + z, a + d + z], MERLONS.chart(1), True)
    require(np.all(core[plan]), "A solid merlon crosses the textured strip")
    return core, b.complete(plan, merlons=40, rows=6)


def open_slots(mesh, alpha, strip):
    """Expand alpha-clipped quads to exact visible rectangles for level-zero QA.

    All cut boundaries are integer texels. Filtering at a 0.5 threshold gives
    the same boundary between the two adjacent, constant-alpha texel centres.
    No prediction is made about lower mip levels or in-game shading.
    """
    corners = mesh.position[mesh.indices.reshape(-1, 3)]
    uv = mesh.uv.reshape(-1, 3, 2)
    u0, v0 = strip.u, strip.v
    mask = (
        (uv[:, :, 0] * 1024 >= u0 - 0.001)
        & (uv[:, :, 0] * 1024 <= u0 + strip.length(strip.count) + 0.001)
        & (uv[:, :, 1] * 1024 >= v0 - 0.001)
        & (uv[:, :, 1] * 1024 <= v0 + strip.height + 0.001)
    ).all(1)
    indices = np.flatnonzero(mask)
    require(
        len(indices) > 0 and len(indices) % 2 == 0 and (indices[1::2] == indices[::2] + 1).all(),
        "Unpaired cutout faces",
    )
    if alpha.shape != (1024, 1024):
        raise ValueError("Expected 1024 alpha clip")
    xyz = []
    tex = []
    norm = []
    panels = 0
    for i, j in indices.reshape(-1, 2):
        chart = uv[i : j + 1].reshape(6, 2) * 1024
        points = corners[i : j + 1].reshape(6, 3)
        upper = int(round(chart[:, 0].max()))
        length = upper - u0
        box = np.array([[u0, v0], [upper, v0], [upper, v0 + strip.height], [u0, v0 + strip.height]])
        diff = np.linalg.norm(box[:, None, :] - chart[None, :, :], axis=2)
        require(np.max(diff.min(1)) < 0.001 and np.max(diff.min(0)) < 0.001, "Nonrectangular strip UV")
        a, b, c, d = points[np.argmin(diff, axis=1)]
        require(np.allclose(c - b, d - a, atol=0.00005, rtol=0), "Nonaffine clipped panel")
        sample = alpha[::-1][v0 : v0 + strip.height, u0:upper]
        require(
            (sample == sample[0]).all() and ((sample == 0) | (sample == 255)).all(), "Ambiguous strip alpha"
        )
        visible = sample[0] >= 128
        require(
            np.array_equal(visible, np.arange(length) % strip.period < strip.width), "Incorrect column mask"
        )
        breaks = np.flatnonzero(np.diff(np.r_[False, visible, False])).reshape(-1, 2)
        sign = np.cross(points[1] - points[0], points[2] - points[0]) @ np.cross(b - a, d - a)
        require(abs(sign) > 1.0e-12, "Invalid panel winding")
        for begin, end in breaks:
            start = a + (b - a) * (begin / length)
            stop = a + (b - a) * (end / length)
            rect = np.array([start, stop, stop + d - a, start + d - a])
            sub = box.astype(float)
            sub[:, 0] = np.where(box[:, 0] == u0, u0 + begin, u0 + end)
            for ids in ([0, 1, 2], [0, 2, 3]):
                if sign < 0:
                    ids = ids[::-1]
                xyz.append(rect[ids])
                tex.append(sub[ids] / 1024)
                norm.append(mesh.normal[3 * i : 3 * i + 3])
        panels += 1
    vertices = np.concatenate([corners[~mask], xyz]).reshape(-1, 3)
    charts = np.concatenate([uv[~mask], tex]).reshape(-1, 2)
    ns = np.concatenate([mesh.normal.reshape(-1, 3, 3)[~mask], norm]).reshape(-1, 3)
    index = np.arange(len(vertices), dtype=np.int32)
    return clone(
        mesh,
        position=vertices,
        indices=index,
        normal=ns,
        uv=charts,
        sizes=np.full(len(vertices) // 3, 3, dtype=np.int32),
    ), panels


def check_views(original, shown, windows, core, depth_m=0.15):
    summary = []
    for res, views in [
        (384, CHECK),
        (640, [(a, h) for h in (0, 11, 26, 49, 67, 82) for a in np.arange(5, 360, 10)]),
        (455, [(a, h) for h in (2, 16, 39, 61, 77) for a in np.arange(2.5, 360, 7.5)]),
    ]:
        metrics = exterior(original, shown, windows, views, res, structural=core, depth_m=depth_m)
        check_exterior(metrics)
        summary.append(metrics)
    return dict(summary[0], additional_views=summary[1:])


def prepare(doc, mesh, source_id, windows, stem, maps):
    asset = stem.removesuffix("_LOD2")
    require(SOURCES[asset] == source_id, "Unknown baked mesh")
    plans = parse(Path(__file__).with_name("retained-faces.json").read_bytes())
    n = len(mesh.sizes)
    row = plans[stem]
    ids = row["keep"]
    size = row["candidates"]
    require(sorted(set(ids)) == ids and 0 <= ids[0] <= ids[-1] < size, stem)
    plan = np.zeros(size, bool)
    plan[ids] = True
    depth = 0.15
    if asset == FIELD:
        from field import stadium

        core, assembly = stadium(mesh, plan)
        strip, count, method = PILLARS, 24, "baked_stadium"
        # For the 229 m venue include a scale-aware depth test (half a
        # pixel across a 256 px view) as well as the absolute 15 cm metric.
        depth = max(depth, float(np.ptp(mesh.position, axis=0).max()) / 512.0)
    else:
        require(size == n and asset == MEMORIAL, stem)
        core, assembly = memorial(mesh, plan)
        strip, count, method = MERLONS, 30, "baked_merlons"
    keep, faces, charts, details = assembly
    geo = doc.one("Objects").one("Geometry")
    replace(geo, mesh, keep, faces, charts)
    candidate = read_mesh(encode_fbx(doc))
    require(not measure(candidate, stem)["flags"] and len(candidate.sizes) <= 500, "Invalid baked mesh")
    verify_corners(mesh, candidate, keep)
    with Image.open(maps["BaseColor"]) as im:
        shown, panels = open_slots(candidate, np.asarray(im.getchannel("A")), strip)
    require(panels == count, "Missing clipped faces")
    validation = check_views(mesh, shown, windows, core, depth)
    validation.update(backing(mesh, shown, windows))
    details.update(panels=panels, virtual_triangles=len(shown.sizes))
    return candidate, dict(
        method=method,
        retained=int(keep.sum()),
        added=len(faces),
        triangles=len(candidate.sizes),
        details=details,
        validation=validation,
    )


def displayed(mesh, record, image):
    if mesh.info["mesh"] == "KellerCenter_LOD1":
        from panels import keller

        return keller(mesh, image)
    for action in record["changes"]:
        if action.startswith("post_rows_"):
            from railings import displayed as show_rail

            return show_rail(mesh, action, image)
        if action.startswith("hall_relief_"):
            from hall_atlas import displayed as show_hall

            return show_hall(mesh, action, image)
        if action.startswith("architectural_cutout_"):
            from projected import displayed as show_projection

            return show_projection(mesh, action, image)
        if action.startswith("quadrangle_"):
            from quadrangle import displayed as show_quadrangle

            return show_quadrangle(mesh, action, image)
    for name, strip in (("merlon_strip", MERLONS), ("stadium_track_arch_posts", PILLARS)):
        if name in record["changes"]:
            return open_slots(mesh, np.asarray(image.getchannel("A")), strip)[0]
    return mesh
