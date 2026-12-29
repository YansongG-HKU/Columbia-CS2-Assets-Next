"""Orthographic QA previews of the verified geometry. No game shaders or external resources."""

from pathlib import Path
import argparse
import numpy as np
from PIL import Image
import cv2
from geometry import read_mesh
from pack import parse, require, sha, check_name
from lod import raster, project

# Native shader surfaces are semantic overlays. The base is the staged RGB map.
COLORS = {
    "Win": [55, 118, 144],
    "Wim": [111, 141, 154],
    "Gls": [119, 186, 194],
    "Wat": [64, 141, 172],
    "Gra": [106, 148, 85],
}
BACK = [237, 241, 240]


def view(parts, ref, texture, angle, res):
    """Use the same orthographic scale for all three distances and both cameras."""
    offsets = [0]
    vertices = []
    normals = []
    uv = []
    tags = []
    indices = []
    for tag, m in parts:
        f = m.triangles()
        indices.append(m.indices[f] + offsets[-1])
        offsets.append(offsets[-1] + len(m.position))
        vertices.append(m.position)
        normals.append(m.normal[f])
        uv.append(m.uv[f])
        tags.append(np.full(len(f), list(COLORS).index(tag) + 1 if tag else 0, np.uint8))
    pos = np.vstack(vertices)
    faces = np.vstack(indices).astype(np.int32)
    n = np.vstack(normals)
    mapping = np.vstack(uv)
    category = np.concatenate(tags)
    colors = np.array([[0.0, 0.0, 0.0], *COLORS.values()])
    projected = project(np.vstack((pos, ref)), angle, 24, res)
    # Only the eight reference corners are synthetic. Fit all stages in
    # an identical bounding box, including native glass and window panes.
    projected = projected[: len(pos)]
    projected[:, :2] = (projected[:, :2] - (res - 1) / 2) * 0.928 + (res - 1) / 2
    hit, z = raster(projected, faces, np.ones(len(faces), bool), res)
    screen = np.empty((res, res, 3), np.uint8)
    screen[:] = BACK
    multi = isinstance(texture, list)
    if multi:
        require(len(texture) == len(parts), "Assembly texture count")
        part_ids = np.concatenate([np.full(len(f), i, np.int32) for i, f in enumerate(indices)])
    a = np.deg2rad(angle - 47)
    key = np.array([np.sin(a) * 0.74, 0.673, np.cos(a) * 0.74])
    values = np.flatnonzero(hit.ravel() >= 0)
    require(len(values) > 0, "No front surface")
    for start in range(0, len(values), 32768):
        y, x = np.divmod(values[start : start + 32768], res)
        k = hit[y, x]
        p = projected[faces[k], :2]
        e, d = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        dx, dy = x - p[:, 0, 0], y - p[:, 0, 1]
        det = e[:, 0] * d[:, 1] - e[:, 1] * d[:, 0]
        b = (dx * d[:, 1] - dy * d[:, 0]) / det
        c = (dy * e[:, 0] - dx * e[:, 1]) / det
        bary = np.column_stack((1 - b - c, b, c))
        normal = np.einsum("ni,nij->nj", bary, n[k])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        coord = np.einsum("ni,nij->nj", bary, mapping[k])
        if multi:
            base = np.zeros((len(k), 3), float)
            ids = part_ids[k]
            for i in np.unique(ids):
                if texture[i] is None:
                    require(parts[i][0] in COLORS, "Missing body texture")
                    continue
                size = texture[i].shape[0]
                use = ids == i
                u, v = np.clip((coord[use] * size).astype(int), 0, size - 1).T
                base[use] = texture[i][size - v - 1, u]
        else:
            size = texture.shape[0]
            u, v = np.clip((coord * size).astype(int), 0, size - 1).T
            base = texture[size - v - 1, u].astype(float)
        surface = category[k]
        mask = surface > 0
        base[mask] = colors[surface[mask]]
        diffuse = 0.64 + 0.48 * np.clip(normal @ key, 0, 1) + 0.05 * np.maximum(0, normal[:, 1])
        shaded = base * diffuse[:, None] + [4, 6, 7]
        screen[y, x] = np.rint(shaded).clip(0, 255).astype(np.uint8)
    # Depth outlines are an inspection aid for the fine facades, driven by
    # measured depth discontinuities only.
    valid = hit >= 0
    z[~valid] = z[valid].min() - 1.0
    steep = cv2.dilate(z.astype(np.float32), np.ones((3, 3), np.uint8)) - z
    edges = valid & (steep > max(0.15, float(np.ptp(pos, axis=0).max()) * 0.006))
    screen[edges] = (screen[edges] * 0.82).astype(np.uint8)
    return Image.fromarray(screen[::-1].copy()).resize((res // 2, res // 2), Image.Resampling.LANCZOS)


def original(info, evidence, manifest):
    """Resolve the source base colours before any mid-tier rebinding or atlas edits."""
    import posixpath

    key, folder = info["asset"], info["directory"]

    def checked(rel):
        prefix = manifest["changes"].get(rel, {}).get("folder", "reference")
        require(prefix in ("reference", "separated"), "Unexpected evidence folder")
        path = evidence / prefix / check_name(rel)
        require(
            path.resolve().is_relative_to(evidence.resolve())
            and sha(path.read_bytes()) == manifest["expected"][rel],
            rel,
        )
        return path

    meshes = {}
    for name, record in info["meshes"].items():
        rel = folder + "/" + name + ".fbx"
        require(record["input_sha256"] == manifest["expected"][rel], rel)
        meshes[name] = checked(rel)
    cfg = parse(checked(folder + "/settings.json").read_bytes())
    maps = []
    for suffix in ("", "_LOD1", "_LOD2"):
        name = key + suffix + "_BaseColor.png"
        rel = posixpath.normpath(posixpath.join(folder, cfg.get("sharedAssets", {}).get(name, name)))
        if rel not in manifest["expected"] and suffix and name not in cfg.get("sharedAssets", {}):
            require(suffix == "_LOD1" or info.get("explicit_far_sharing"), name)
            maps.append(maps[0])
        else:
            require(rel.endswith("_BaseColor.png"), rel)
            maps.append(checked(rel))
    return meshes, maps


def render(info, root, folder, res=864, prior=None):
    a = info["asset"]
    src = root / info["directory"]
    parts = [[], [], []]
    for n, rec in info["meshes"].items():
        path = prior[0][n] if prior else src / (n + ".fbx")
        raw = path.read_bytes()
        require(sha(raw) == rec["input_sha256" if prior else "output_sha256"], n)
        tail = n[len(a) :]
        tier = int(tail[4]) if tail.startswith("_LOD") else 0
        tag = tail[5:] if tier else tail
        tag = tag.lstrip("_")
        require(not tag or tag in COLORS, n)
        parts[tier].append((tag, read_mesh(raw)))
    bounds = np.array(
        [[r[key]["min_m"], r[key]["max_m"]] for r in info["meshes"].values() for key in ("before", "after")]
    )
    lo, hi = bounds[:, 0].min(0), bounds[:, 1].max(0)
    ref = np.array([[x, y, z] for x in [lo[0], hi[0]] for y in [lo[1], hi[1]] for z in [lo[2], hi[2]]])
    angle = -30 if hi[0] - lo[0] >= hi[2] - lo[2] else -60
    pics = {}
    for j, items in enumerate(parts):
        suffix = "" if j == 0 else "_LOD" + str(j)
        data = info["textures"][a + suffix + "_BaseColor.png"]
        texture = prior[1][j] if prior else root / data["path"]
        if not prior:
            require(sha(texture.read_bytes()) == data["output_sha256"], str(texture))
        with Image.open(texture) as image:
            rgb = np.asarray(image.convert("RGB"))
            from cutouts import displayed

            if prior and a == "KellerCenter" and j == 1:
                from panels import keller

                items = [(tag, mesh if tag else keller(mesh, image)) for tag, mesh in items]
            if not prior:
                items = [(tag, mesh if tag else displayed(mesh, data, image)) for tag, mesh in items]
        for side, rotation in (("A", 0), ("B", 180)):
            name = f"{a}-{j}{side}.webp"
            preview = view(items, ref, rgb, angle + rotation, res)
            preview.save(folder / name, "WEBP", quality=91, method=4)
            with Image.open(folder / name) as im:
                im.load()
                require(im.size == (res // 2, res // 2), name)
            pics[name] = sha((folder / name).read_bytes())
        del rgb
    return pics


def batch(evidence, root, folder, only=None, before=False):
    import json

    folder.mkdir(exist_ok=True, parents=True)
    data = parse((evidence / "build.json").read_bytes())
    manifest = parse((evidence / "inputs.json").read_bytes()) if before else None
    inventory = {}
    for a, row in data["families"].items():
        if only and only != a:
            continue
        prior = original(row, evidence, manifest) if before else None
        inventory.update(render(row, root, folder, prior=prior))
        print(a, len(inventory), flush=True)
    require(inventory, "No previews")
    report = folder / "images.json"
    if only and report.exists():
        previous = parse(report.read_bytes())
        for key, h in previous.items():
            if key not in inventory:
                require(sha((folder / check_name(key)).read_bytes()) == h, "Stale preview " + key)
                inventory[key] = h
    report.write_text(json.dumps(inventory, sort_keys=True, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--only")
    parser.add_argument("--before", action="store_true")
    batch(**vars(parser.parse_args()))
