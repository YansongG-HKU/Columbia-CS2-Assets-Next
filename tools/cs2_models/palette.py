"""Put constant source samples in protected, mip-aligned tiles shared by all LOD consumers."""

from collections import defaultdict
from dataclasses import dataclass, field
import posixpath
import numpy as np
from PIL import Image
from pack import require, parse, sha
from geometry import area_uv, read_mesh
from rooms import put_uv
from textures import ROLES, exclusive


def consumers(root, manifest):
    shared = set()
    for name in manifest:
        if not name.endswith("/settings.json"):
            continue
        path = root / "reference" / name
        if not path.is_file():
            continue
        cfg = parse(path.read_bytes())
        parent = posixpath.dirname(name)
        for value in cfg.get("sharedAssets", {}).values():
            target = posixpath.normpath(posixpath.join(parent, value))
            if posixpath.dirname(target) != parent:
                shared.add(target)
    return shared


def reserve(uv, count, side):
    # Block conservative bounding rectangles, including a margin for filtering.
    # The border is unavailable even if no authored face enters it.
    for block in (64, 32, 16, 8):
        n = side // block
        pad = max(16, block // 2)
        diff = np.zeros((n + 1, n + 1), np.int32)
        low = np.floor((uv.min(1) * side - pad) / block).astype(int).clip(0, n)
        high = (np.floor((uv.max(1) * side + pad) / block).astype(int) + 1).clip(0, n)
        for u, v, sign in (
            (low[:, 0], low[:, 1], 1),
            (low[:, 0], high[:, 1], -1),
            (high[:, 0], low[:, 1], -1),
            (high[:, 0], high[:, 1], 1),
        ):
            np.add.at(diff, (v, u), sign)
        blocks = diff.cumsum(0).cumsum(1)
        start = max(1, pad // block)
        rows, cols = np.nonzero(blocks[start : n - start, start : n - start] == 0)
        if len(rows) >= count:
            centers = (np.column_stack((cols[:count], rows[:count])) + start + 0.5) * block
            return centers.astype(int), block, pad
    raise ValueError("No unoccupied palette tiles")


def point_mask(uv):
    return (np.ptp(uv, axis=1).max(axis=1) < 1e-12) & (np.abs(area_uv(uv)) <= 1e-14)


def sample(image, points, role):
    size = image.shape[0]
    xy = (points * [1, -1] + [0, 1]) * size - 0.5
    x, y = np.floor(xy).astype(int).T
    dx, dy = (xy - np.floor(xy)).T
    colour = np.zeros((len(xy), image.shape[2]))
    srgb = role in ("BaseColor", "Emissive")
    for i in (0, 1):
        for j in (0, 1):
            px = image[(y + j) % size, (x + i) % size] / 255.0
            if srgb:
                rgb = px[:, :3]
                px[:, :3] = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
            colour += px * (((dx if i else 1 - dx) * (dy if j else 1 - dy))[:, None])
    if srgb:
        rgb = colour[:, :3]
        colour[:, :3] = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - 0.055)
    values = np.clip(np.rint(colour * 255), 0, 255).astype(np.uint8)
    conflicts = 0
    if role == "ControlMask":
        conflicts = exclusive(values[:, None, :])
    return values, conflicts


@dataclass
class Palette:
    old: np.ndarray
    centers: np.ndarray
    block: int
    side: int
    guard: int
    protected: set
    samples: dict = field(default_factory=dict)

    def report(self):
        return dict(
            tiles=len(self.old),
            tile_side=self.block,
            side=self.side,
            guard=self.guard,
            layout_sha256=sha(self.old.tobytes() + self.centers.astype("<i4").tobytes()),
            maps=self.samples,
        )

    def paint(self, img, role, path):
        require(img.size == (self.side, self.side), "Staged atlas size changed")
        if all(lo == hi for lo, hi in img.getextrema()):
            self.samples[role] = dict(constant=True, changed_pixels=0)
            return img, False
        require(path not in self.protected, "A shared nonconstant atlas would need separate inspection")
        pixels = np.array(img)
        values, conflicts = sample(pixels, self.old, role)
        changed = 0
        half = self.block // 2
        for (x, v), colour in zip(self.centers, values):
            y = self.side - v
            tile = pixels[y - half : y + half, x - half : x + half]
            changed += int(np.count_nonzero((tile != colour).any(2)))
            tile[:] = colour
        self.samples[role] = dict(
            constant=False,
            changed_pixels=changed,
            control_conflicts=conflicts,
            samples_sha256=sha(values.tobytes()),
        )
        return (Image.fromarray(pixels), True) if changed else (img, False)

    def expand(self, geo, mesh):
        uv = mesh.uv.reshape(-1, 3, 2).copy()
        selected = point_mask(uv)
        count = int(selected.sum())
        if not count:
            return {}
        table = {tuple(x): i for i, x in enumerate(self.old)}
        indices = np.array([table[tuple(point)] for point in uv[selected, 0]])
        offset = directions(geo, selected)
        center = self.centers[indices, None, :]
        width = max(2, self.block // 4)
        chart = (center + offset * width) / self.side
        # Retain a usable triangle under optional half-precision UV conversion.
        thin = np.abs(area_uv(chart.astype(np.float16).astype(float))) < 0.25 / self.side**2
        if thin.any():
            template = np.array([[-1.0, -1.0], [1.0, -1.0], [0.0, 1.0]])
            normal = np.sign(area_uv(chart[thin]))
            template = template[None, :, :] * np.stack((np.ones(len(normal)), normal), axis=1)[:, None, :]
            chart[thin] = (center[thin] + template * width) / self.side
        require((np.abs(area_uv(chart.astype(np.float16).astype(float))) > 0).all(), "Half UV collapse")
        require(np.max(np.abs(chart * self.side - center)) <= self.block / 2 - 1, "Palette overrun")
        uv[selected] = chart
        put_uv(geo, uv)
        return dict(swatch_faces=count, thin_charts=int(thin.sum()))


def plan(paths, asset, targets, ref, protected):
    grouped = defaultdict(list)
    for level in ("", "_LOD1", "_LOD2"):
        stem = asset + level
        role_paths = tuple(targets[stem + "_" + role + ".png"] for role in ROLES)
        grouped[role_paths].append(stem)
    by_stem = {}
    by_path = {}
    for members, stems in grouped.items():
        arrays = []
        for stem in stems:
            m = read_mesh(paths[stem].read_bytes())
            require(np.isin(m.sizes, [3, 4]).all(), "Unsupported palette polygon")
            arrays.append(m.uv[m.triangles()])
        tri = np.vstack(arrays)
        active = point_mask(tri)
        if not active.any():
            continue
        require((tri.min() >= -1e-7) and tri.max() <= 1.0000001, "Unexpected wrap in point samples")
        unique = np.unique(tri[active, 0], axis=0)
        with Image.open(ref / members[0]) as base:
            side = max(512, base.width)
        if all("_LOD2" in s for s in stems):
            side = min(1024, side)
        centers, block, guard = reserve(tri[~active], len(unique), side)
        # A nonconstant map used by a different family or atlas must not
        # be painted using just this group's free regions.
        others = {n for k in grouped if k != members for n in k}
        palette = Palette(unique, centers, block, side, guard, protected | others)
        for stem in stems:
            by_stem[stem] = palette
        for path in members:
            by_path[path] = palette
    return by_stem, by_path


def directions(geo, keep):
    """Project each triangle in the previous local tangent direction where defined."""
    from surfaces import streams, normal

    verts, faces = streams(geo)
    pos = verts[faces[keep]]
    pos -= pos.mean(axis=1, keepdims=True)
    edge = pos[:, 1] - pos[:, 0]
    n = normal(np.cross(edge, pos[:, 2] - pos[:, 0]))
    axis = edge.copy()
    hand = np.ones(len(n))
    if geo.all("LayerElementTangent"):

        def vectors(tag):
            layer = geo.one("LayerElement" + tag)
            require(
                layer.one("MappingInformationType").get() == "ByPolygonVertex"
                and layer.one("ReferenceInformationType").get() == "Direct",
                "Tangent storage",
            )
            return layer.one(tag + "s").array().reshape(-1, 3, 3)[keep].mean(1)

        original = vectors("Tangent")
        projected = original - (original * n).sum(1, keepdims=True) * n
        use = np.linalg.norm(projected, axis=1) > 1e-5
        axis[use] = projected[use]
        hand[(np.cross(n, axis) * vectors("Binormal")).sum(1) < 0] = -1
    axis = normal(axis)
    up = np.cross(n, axis) * hand[:, None]
    chart = pos @ np.stack([axis, up], axis=-1)
    span = np.abs(chart).max(axis=1, keepdims=True)
    require((span > 1e-15).all(), "Singular palette direction")
    chart /= span
    return chart
