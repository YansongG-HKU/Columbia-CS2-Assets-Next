"""Bake the source wall relief onto separate 1024 maps. Addresses are lower left."""

from dataclasses import replace
from collections import Counter
import numpy as np
import cv2
from PIL import Image
from scipy.ndimage import distance_transform_edt

from cutouts import finish_texture
from geometry import read_mesh
from hall_geometry import KENT, DONOR, SOURCES, structure, walls, facade_maps, relief
from lod import component_ids
from pack import require, sha
from panels import Panel, expand
from surfaces import normal, corner_basis
from textures import ROLES, exclusive

PREFIX = "hall_relief_"
QUAD = np.array([[0, 1, 2], [0, 2, 3]])
# 32x32 swatches, with separate gutter areas. Chimneys use brick with stone caps.
TILES = (
    "stone",
    "facade",
    "roof",
    "trim",
    "ground",
    "door",
    "column",
    "terrace",
    "garden",
    "lamp",
    "treads",
    "flight",
)


def surface_key(name, face):
    if name == "chimney":
        return "trim" if np.ptp(face[:, 1]) < 0.0001 else "facade"
    if name == "stair" and np.ptp(face[:, 2]) > 2.99 and np.ptp(face[:, 1]) > 2.0:
        return "flight"
    return {"step": "stone", "stair": "stone", "entablature": "trim"}.get(name, name)


def corner(name):
    if name == "flight":
        return np.array([940, 932])
    index = TILES.index(name)
    return np.array([778 + 48 * (index % 3), 704 + 52 * (index // 3)])


def material_chart(name, face):
    tile = surface_key(name, face)
    cross = np.cross(face[1] - face[0], face[2] - face[0])
    ax = np.argmax(np.abs(cross))
    if tile == "flight":
        # The outer flights run sideways, with a 3 m wide tread.
        xy = np.column_stack((face[:, 2], face[:, 1]))
        extent = np.array([64, 52 if face[:, 1].max() < 5 else 76])
        return (corner(tile) + extent * (xy - xy.min(0)) / np.ptp(xy, axis=0)) / 1024.0
    elif tile == "treads":
        # The short stair between the pillars runs back toward the facade.
        xy = np.column_stack((face[:, 0], face[:, 1]))
    else:
        xy = face[:, ((2, 1), (0, 2), (0, 1))[ax]]
    require(np.ptp(xy, axis=0).min() > 1.0e-6, "Empty architectural island")
    # Use the same mapping for the two halves of sloping rail and stair faces.
    if tile == "treads":
        return (
            corner(tile) + np.column_stack(((xy[:, 0] + 3.4) * 30 / 6.8, (xy[:, 1] - 4.56) * 30 / 0.8)) + 1
        ) / 1024.0
    return (corner(tile) + 1 + 30 * (xy - xy.min(0)) / np.ptp(xy, axis=0)) / 1024.0


def geometry(main, key):
    body, labels = structure(main, key)
    uv = [material_chart(n, q) for n, q in zip(labels, body)]
    panels = Counter()
    pieces = []
    for p, xyz, *_ in facade_maps(main, key):
        panels[p] += 1
        pieces.extend(xyz[QUAD])
        uv.extend(p.uv()[QUAD])
    return np.vstack([body, pieces]), np.asarray(uv), panels


def panel_counts(key):
    # The independent renderer has only the delivered PNG, meshes and settings.
    for wall in walls(key):
        x = wall.lane
        for j in range(2):
            yield relief(key, wall, j)[0], 1 + int(j == 0 and (key != KENT or x == 8))
        for j in range(2):
            u = 940 + 46 * j if x != 778 else 778 + 46 * j
            y = 8 + ((x > 8) * 2 + wall.slot) * 230 if x != 778 else 468
            yield Panel(u, y, u + 30, y + 214, ()), 1
        for j in range(2):
            y = 928 + (wall.slot * 2 + j) * 24
            yield Panel(x, y, x + wall.lane_width, y + 8, ()), 2


def displayed(mesh, action, image):
    key = action.removeprefix(PREFIX)
    require(key in SOURCES, "Unknown hall")
    pixels = np.asarray(image.getchannel("A"))[::-1]
    sections = {}
    for p, count in panel_counts(key):
        x, y, u, v = p.region()
        sections[replace(p, pixels=pixels[y:v, x:u].tobytes())] = count
    return expand(mesh, image, sections)


def tile_grid(main, key, t, uv):
    groups = component_ids(main)
    kent = key == KENT
    cross = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    areas = np.linalg.norm(cross, axis=1)
    up = normal(cross)[:, 1]
    roof = 519 if kent else 422
    ids = (
        0,
        7 if kent else 10,
        roof,
        12 if kent else 15,
        3149 if kent else 2805,
        2373 if kent else 2145,
        2594 if kent else 15,
        3150 if kent else 2806,
        0 if kent else 2808,
        0 if kent else 2220,
    )
    ii, jj = np.indices((32, 32))
    # A parallelogram entirely inside the selected donor UV triangle.
    a = 0.04 + 0.43 * (ii + 0.5) / 32.0
    b = 0.04 + 0.43 * (jj + 0.5) / 32.0
    picks = np.stack((1 - a - b, b, a), axis=-1)
    for tile, index in zip(TILES, ids):
        mask = groups == index
        if tile in ("ground", "garden", "roof"):
            mask &= up > 0.9
        if tile == "column":
            mask &= np.abs(up) < 0.1
        require(mask.any(), "Swatch group empty")
        face = np.argmax(np.where(mask, areas, -1.0))
        yield tile, picks @ uv[face]
    # Project the upper tread of each original step. The UV progression
    # follows the real stair dimensions, including the two different rises.
    for tile in ["flight", "treads"]:
        if tile == "treads" and not kent:
            continue
        if tile == "flight":
            g = 3153 if kent else 2813
            lo = t[groups == g][:, :, 2].min()
            # Use the right flight for both sides (mirrored in world space).
            sel = (groups == g) & (up > 0.999) & (t[:, :, 0].min(1) > 1.49) & (t[:, :, 2].max(1) < lo + 3.01)
        else:
            sel = np.isin(groups, np.arange(2690, 2696)) & (up > 0.999)
        faces = np.flatnonzero(sel)
        levels = np.unique(t[sel, :, 1].mean(1).round(3))
        require(len(levels) == ((26 if kent else 38) if tile == "flight" else 6), "Tread count")
        uvs = []
        for h in levels:
            j = faces[t[faces, :, 1].mean(1).round(3) == h][0]
            uvs.append(uv[j])
        steps = np.array(uvs)
        if tile == "flight":
            # The two faces of each real stair are sampled separately.
            # The level count determines the physical height of the chart.
            riser = (
                (groups == g)
                & (t[:, :, 0].min(1) > 1.49)
                & (t[:, :, 0].max(1) < (9 if kent else 13))
                & (t[:, :, 2].max(1) < lo + 3.01)
            )
            riser &= normal(cross)[:, 0] > 0.99
            outside = t[faces, :, 0].max(1)
            chart = []
            for i, height in enumerate(levels):
                outer = outside[t[faces, :, 1].mean(1).round(3) == height].max()
                face = np.flatnonzero(riser & (abs(t[:, :, 0] - outer).max(1) < 0.0001))
                require(len(face) == 2, "Riser layout changed")
                chart.extend([uv[face[0]], steps[i]])
            along = 0.04 + 0.43 * (np.arange(64) + 0.5) / 64.0
            weights = np.column_stack([0.72 - along, along, np.full(64, 0.28)])
            yield tile, np.einsum("jk,ikm->ijm", weights, np.array(chart))
        else:
            yield (
                tile,
                np.einsum(
                    "ijk,ikm->ijm",
                    picks,
                    steps[np.minimum(np.arange(32) * len(levels) // 32, len(levels) - 1)],
                ),
            )


def plan(main, key):
    xyz = main.position[main.indices.reshape(-1, 3)]
    uv = main.uv.reshape(-1, 3, 2)
    # One set of lookup coordinates for all PBR channels. No gamma conversion
    # or premultiplication is applied to the packed data.
    addr = np.zeros((1024, 1024, 2), np.float32)
    alpha = np.full((1024, 1024), 255, np.uint8)
    rotate = np.zeros((1024, 1024, 2, 2), np.float32)
    rotate[:, :, 0, 0] = rotate[:, :, 1, 1] = 1
    busy = np.zeros((1024, 1024), bool)

    def put(x, y, sample, ink=None, frame=None):
        v, u = np.array([y, x]) + sample.shape[:2]
        dst = np.s_[y - 8 : v + 8, x - 8 : u + 8]
        require(
            0 <= x - 8 and 0 <= y - 8 and max(u, v) <= 1016 and not busy[dst].any(), "Hall atlas collision"
        )
        busy[dst] = True
        addr[dst] = np.pad(sample, ((8, 8), (8, 8), (0, 0)), mode="edge")
        if ink is not None:
            alpha[dst] = np.pad(ink, 8, mode="edge")
        if frame is not None:
            rotate[dst] = np.pad(frame, ((8, 8), (8, 8), (0, 0), (0, 0)), mode="edge")

    tiles = dict(tile_grid(main, key, xyz, uv))
    for name, data in tiles.items():
        put(*corner(name), data)
    flat = normal(np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]))
    tangent, bitangent = corner_basis(xyz, uv, flat.repeat(3, axis=0))
    frames = np.stack([tangent[::3], bitangent[::3]], axis=1)
    done = set()
    for p, q, own, screen in facade_maps(main, key):
        if p in done:
            continue
        done.add(p)
        x, y, r, t = p.region()
        ink = p.alpha()
        if own is None:
            tile = tiles["trim"]
            put(x, y, np.tile(tile, ((t - y + 31) // 32, (r - x + 31) // 32, 1))[: t - y, : r - x], ink)
            continue
        row, col = np.nonzero(ink)
        ids = own[row, col]
        require(len(ids) and ids.min() >= 0, "Empty facade layer")
        abc = screen.reshape(-1, 3, 3)[ids, :, :2]
        origin = abc[:, 0]
        delta = np.stack([col, row], axis=1) - origin
        inv = np.linalg.inv(abc[:, 1:] - origin[:, None])
        st = np.einsum("ni,nij->nj", delta, inv)
        bary = np.column_stack((1 - st.sum(1), st))
        coords = np.einsum("ni,nij->nj", bary, uv[ids])
        nearest = distance_transform_edt(ink == 0, return_distances=False, return_indices=True)
        lookup = np.zeros(ink.shape, int)
        lookup[row, col] = np.arange(len(row))
        block = lookup[tuple(nearest)]
        u, v = q[1] - q[0], q[3] - q[0]
        basis = np.array([u / np.linalg.norm(u), v / np.linalg.norm(v)])
        orientation = basis @ frames[ids].transpose(0, 2, 1)
        put(x, y, coords[block], ink, orientation[block])
    require(
        np.isfinite(addr).all() and addr.min() >= -1e-6 and addr.max() <= 1.000001,
        "Bad projection coordinates",
    )
    return addr, alpha, rotate, busy, key


def paint(source, role, mapping):
    addr, alpha, rotation, busy, key = mapping
    require(source.size == (4096, 4096) and source.mode in ("RGB", "RGBA"), "Different hall PBR source")
    source = np.asarray(source)
    result = cv2.remap(
        source,
        addr[:, :, 0] * 4096.0 - 0.5,
        (1 - addr[:, :, 1]) * 4096.0 - 0.5,
        cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if role == "BaseColor":
        require(result.shape[2] == 3, "Source base is no longer opaque")
        result = np.dstack((result, alpha))
    elif role == "Normal":
        xy = result[:, :, :2].astype(np.float32) / 127.5 - 1
        xy = np.einsum("ijkl,ijl->ijk", rotation, xy)
        z = np.sqrt(np.maximum(0.0, 1.0 - np.sum(xy * xy, axis=-1)))
        result[:, :, :3] = np.rint((np.dstack((xy, z)) + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        result[~busy, :3] = [128, 128, 255]
        # Project the world up and riser normals into the slope frame.
        count, rise = (26, 4.4) if key == KENT else (38, 6.4)
        x, y = corner("flight")
        angle = np.arctan2(rise / count, 0.28)
        # Average over each half of a projected stair pitch. At distance
        # the positive/negative V contributions cancel into a flat normal.
        side = np.sin(angle)
        stair = 127.5 * (np.array([[0, -side, np.cos(angle)], [0, side, np.cos(angle)]]) + 1)
        strips = np.tile(np.rint(stair).astype(np.uint8)[:, None, :], (count, 64, 1))
        result[y - 8 : y + 2 * count + 8, x - 8 : x + 72, :3] = np.pad(
            strips, ((8, 8), (8, 8), (0, 0)), mode="edge"
        )
    elif role == "ControlMask":
        exclusive(result)
    elif role == "MaskMap":
        result[:, :, 2] = 0
    return Image.fromarray(result[::-1])


def bake(key, source, targets, root, dest, protected, manifest):
    raw = source.read_bytes()
    require(sha(raw) == DONOR[key], "Different master geometry")
    mapping = plan(read_mesh(raw), key)
    out = {}
    for role in ROLES:
        rel = targets[key + "_LOD2_" + role + ".png"]
        if role == "Emissive":
            with Image.open(root / rel) as image:
                require(
                    image.size == (1024, 1024) and all(hi == 0 for _, hi in image.getextrema()[:3]),
                    "Shared hall emission changed",
                )
            continue
        src = targets[key + "_" + role + ".png"]
        require(
            rel not in protected
            and list(targets.values()).count(rel) == 1
            and rel in manifest
            and src in manifest
            and sha((root / src).read_bytes()) == manifest[src],
            "Unsafe hall atlas replacement",
        )
        with Image.open(root / src) as im:
            output = paint(im, role, mapping)
        out[rel] = finish_texture(dest / rel, output, PREFIX + key)
    return out
