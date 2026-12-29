"""Small orthographic bakes in unoccupied regions of the authored far atlas."""

import cv2
import numpy as np
from PIL import Image
from cutouts import finish_texture
from projection import project_atlas, decode, encode
from lod import component_ids
from textures import png_profile
from pack import require, sha
from geometry import read_mesh

SAIEH = (350, 542, 72, 456)


def saieh_tower(mesh):
    # All four brick faces repeat the same three arches. Bake from the +Z face.
    g = component_ids(mesh)
    xyz = mesh.position[mesh.indices.reshape(-1, 3)]
    front = (g == 550) & (xyz[:, :, 2].min(1) > 5.53)
    require(front.sum() == 4, "Tower wall layout")
    selected = front | np.isin(g, [564, 565, 568, 569, 572, 573])
    lo, hi = xyz[front].min((0, 1)), xyz[front].max((0, 1))
    _, _, width, height = SAIEH
    surface = xyz[selected].copy()
    surface[:, :, :2] = (surface[:, :, :2] - lo[:2]) / (hi[:2] - lo[:2]) * [width, height]
    uv = mesh.uv.reshape(-1, 3, 2)[selected]
    return SAIEH, project_atlas(surface, uv, width, height, mesh.uv[3 * 51 : 3 * 52].mean(0))


AUTHORS = {"SaiehHall": saieh_tower}


def bake(asset, source, maps, targets, root, dest, protected):
    from far import RECIPES

    raw = source.read_bytes()
    require(sha(raw) == RECIPES[asset + "_LOD2"][0], "Unreviewed facade input")
    mesh = read_mesh(raw)
    (u, v, w, h), coordinates = AUTHORS[asset](mesh)
    mask = np.zeros((1024, 1024), np.uint8)
    for poly in mesh.uv.reshape(-1, 3, 2):
        cv2.fillConvexPoly(mask, np.rint(poly * 1024).astype(np.int32), 1)
    pad = 12
    region = np.s_[v - pad : v + h + pad, u - pad : u + w + pad]
    require(
        mask[region].shape == (h + 2 * pad, w + 2 * pad) and not mask[region].any(), "Existing chart overlap"
    )
    out = {}
    for role, rel in maps.items():
        src = root / rel
        with Image.open(src) as im:
            require(im.size == (1024, 1024) and not png_profile(src)["flags"], src.name)
            if role in ("ControlMask", "Emissive"):
                require(all(a == b for a, b in im.getextrema()), "Complex shared map")
                continue
            require(rel not in protected and list(targets.values()).count(rel) == 1, "Shared facade material")
            require(
                role != "BaseColor" or im.mode == "RGB" or im.getextrema()[3][0] == 255,
                "Unexpected alpha clip",
            )
            src_pixels = np.asarray(im)[::-1]
            sample = cv2.remap(
                decode(src_pixels, role),
                coordinates * 1024 - 0.5,
                None,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            tile = cv2.resize(sample, (w, h), interpolation=cv2.INTER_AREA)
            if role == "Normal":
                n = tile[:, :, :3] * 2 - 1
                tile[:, :, :3] = (n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1.0e-6) + 1) * 0.5
            result = src_pixels.copy()
            result[region] = np.pad(encode(tile, role), ((pad, pad), (pad, pad), (0, 0)), mode="edge")
            require(np.array_equal(result[mask != 0], src_pixels[mask != 0]), "Source islands changed")
            out[rel] = finish_texture(dest / rel, Image.fromarray(result[::-1]), "tower_arch_projection")
    return out
