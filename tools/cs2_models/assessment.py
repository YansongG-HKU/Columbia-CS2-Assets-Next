"""Inspect the staged, not intermediate, mesh sets for scale and cross-LOD issues."""

import argparse
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image
import shapely

from geometry import read_mesh, area_uv
from lod import raster, project
from pack import parse, require, sha
from support import trace, points, front_support

LOT = re.compile(r"_(\d+)x(\d+)$")


def placement(asset, body, all_main):
    """Compute fit including all submeshes. Never automatically shrink a school or stadium."""
    lo = np.min([v["min_m"] for v in all_main], axis=0)
    hi = np.max([v["max_m"] for v in all_main], axis=0)
    footprint = 2 * np.maximum(np.abs(lo[[0, 2]]), np.abs(hi[[0, 2]]))
    result = {
        "envelope_m": (hi - lo).round(5).tolist(),
        "grade_bounds_m": [float(lo[1]), float(hi[1])],
        "min_centered_cells": np.maximum(1, np.ceil((footprint - 0.0001) / 8)).astype(int).tolist(),
        "min_shifted_cells": np.maximum(1, np.ceil(((hi - lo)[[0, 2]] - 0.0001) / 8)).astype(int).tolist(),
        "center_xz_m": ((hi + lo)[[0, 2]] * 0.5).round(5).tolist(),
    }
    m = LOT.search(asset)
    if m:
        cells = np.array([int(m[1]), int(m[2])])
        result.update(
            named_cells=cells.tolist(),
            overhang_m=np.maximum(0, (footprint - 8 * cells) / 2).round(5).tolist(),
            exceeds_growable_size=bool(max(cells) > 6),
        )
    p = body.position[body.indices[body.triangles()]]
    h = p[:, :, 1]
    flat = (np.abs(h) < 1e-5).all(1)
    downward = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, 1] < 0
    result.update(
        plane_crossings=int(((h.min(1) < -1e-5) & (h.max(1) > 1e-5)).sum()),
        terrain_plane_faces=int(flat.sum()),
        downward_ground_faces=int((flat & downward).sum()),
        terrain_contact=bool(h.min() <= 1e-4 and h.max() >= -1e-4),
    )
    return result


def room_mapping(base, other):
    """Many far panes are split into triangles. Check remaining UV area, not just vertex count."""
    if np.array_equal(base.uv, other.uv):
        return {"relation": "same_corner_stream", "outside_fraction": 0.0, "retained_fraction": 1.0}
    original = base.uv[base.triangles()]
    reduced = other.uv[other.triangles()]

    # Fast exact membership, including vertex-order changes and visibility culling.
    def key(t):
        return np.array([sorted(map(tuple, tri)) for tri in t]).reshape(len(t), 6)

    old = set(map(tuple, key(original)))
    if all(tuple(row) in old for row in key(reduced)):
        return {
            "relation": "exact_face_subset",
            "outside_fraction": 0.0,
            "retained_fraction": float(np.abs(area_uv(reduced)).sum() / np.abs(area_uv(original)).sum()),
        }
    # Compare area within each of the native 25 room cells. Cross-cell triangles
    # are measured separately in geometry.py.
    pieces = []
    for t in (original, reduced):
        cell = (np.floor(t.mean(1) * 5).astype(int) * [1, 5]).sum(1)
        pieces.append([shapely.union_all(shapely.polygons(t[cell == n])) for n in range(25)])
    source, current = pieces
    area = shapely.area(source).sum()
    kept = shapely.area(current).sum()
    outside = shapely.area(shapely.difference(current, source)).sum()
    require(area > 0 and kept > 0, "Empty window map")
    return {
        "relation": "area_subset" if outside / kept <= 1e-5 else "different",
        "outside_fraction": float(outside / kept),
        "retained_fraction": float((kept - outside) / area),
    }


def normal_usage(mesh, path):
    """Count negative-Z data inside actual body UV triangles at texel centres.

    This is a diagnostic only. OpenGL green orientation and the source bake
    cannot be derived from blue-channel values alone.
    """
    with Image.open(path) as im:
        neg = np.asarray(im.getchannel("B")) < 128
    size = neg.shape[0]
    t = mesh.uv[mesh.triangles()].copy()
    flipped = area_uv(t) > 0
    t[flipped] = t[flipped, ::-1]
    pos = np.zeros((t.size // 2, 3))
    pos[:, :2] = (t.reshape(-1, 2) * [1, -1] + [0, 1]) * size - 0.5
    faces = np.arange(len(pos), dtype=np.int32).reshape(-1, 3)
    owner, depth = raster(pos, faces, np.ones(len(faces), bool), size)
    del depth
    covered = owner >= 0
    return {
        "negative_pixels": int(neg.sum()),
        "inside_uv": int((covered & neg).sum()),
        "covered_pixels": int(covered.sum()),
        "triangles": int(len(np.unique(owner[covered & neg]))),
    }


def projected_pairs(base, other, res=256):
    """Compare authored tiers in one world frame, with or without their shader meshes."""

    def assembled(parts):
        pos = []
        faces = []
        offset = 0
        for m in parts:
            pos.append(m.position)
            faces.append(m.indices[m.triangles()] + offset)
            offset += len(m.position)
        return np.vstack(pos), np.vstack(faces)

    p, f = assembled(base)
    q, g = assembled(other)
    both = np.vstack([p, q])
    for h in (0, 35, 70):
        for a in range(0, 360, 45):
            pos = project(both, a, h, res)
            masks = []
            for verts, tri in ((pos[: len(p)], f), (pos[len(p) :], g)):
                owner, _ = raster(verts, tri, np.ones(len(tri), bool), res)
                masks.append(owner >= 0)
            yield a, h, masks[0], masks[1]


def silhouette(base, other, res=256, capture=None):
    """Choose a deterministic minimum, including tied scores."""
    scores = []
    best = None
    for a, h, first, second in projected_pairs(base, other, res):
        union = (first | second).sum()
        if union:
            sample = (float((first & second).sum() / union), a, h)
            scores.append(sample)
            if capture is not None and (best is None or sample < best):
                best = sample
                capture[:] = [first, second]
    require(scores, "No rendered silhouettes")
    low, a, h = min(scores)
    return dict(
        views=len(scores),
        min_iou=round(low, 6),
        mean_iou=round(float(np.mean([s[0] for s in scores])), 6),
        worst_azimuth=a,
        worst_elevation=h,
    )


def room_registration(base, other):
    """Map coincident UV fragments through both meshes and compare positions in metres."""
    source, target = [m.uv[m.triangles()] for m in (base, other)]
    world, far = [m.position[m.indices[m.triangles()]] for m in (base, other)]
    a, b = shapely.polygons(source), shapely.polygons(target)
    i, j = shapely.STRtree(a).query(b)
    pieces = shapely.intersection(b[i], a[j])
    area = shapely.area(pieces)
    use = area > 1.0e-12
    points, owner = shapely.get_coordinates(pieces[use], return_index=True)
    if not len(points):
        return dict(far_triangles=len(target), unmatched=len(target), min_uv_coverage=0.0)
    target_id, source_id = i[use][owner], j[use][owner]

    def mapped(t, xyz, ids):
        two = t[ids, 1:] - t[ids, 0:1]
        weights = np.einsum("ni,nij->nj", points - t[ids, 0], np.linalg.inv(two))
        return xyz[ids, 0] + np.einsum("ni,nij->nj", weights, xyz[ids, 1:] - xyz[ids, 0:1])

    delta = mapped(target, far, target_id) - mapped(source, world, source_id)
    errors = np.linalg.norm(delta, axis=1)
    normal = np.cross(world[:, 1] - world[:, 0], world[:, 2] - world[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    perp = np.einsum("ni,ni->n", normal[source_id], delta)
    lateral = np.linalg.norm(delta - normal[source_id] * perp[:, None], axis=1)
    cells = [np.floor(u.mean(1) * 5).astype(int) for u in (source, target)]
    inequality = np.any(cells[1][target_id] != cells[0][source_id], axis=1)
    coverage = np.bincount(i[use], weights=area[use], minlength=len(target)) / shapely.area(b)
    return dict(
        far_triangles=len(target),
        unmatched=int((coverage == 0).sum()),
        min_uv_coverage=float(coverage.min()),
        crossed_cells=int(np.unique(target_id[inequality]).size),
        max_distance_m=float(errors.max()),
        max_offset_m=float(np.abs(perp).max()),
        max_in_plane_m=float(lateral.max()),
    )


def tier_loader(info, dest):
    a = info["asset"]
    root = dest / info["directory"]

    def get(name):
        b = (root / (name + ".fbx")).read_bytes()
        require(sha(b) == info["meshes"][name]["output_sha256"], "Unexpected model change " + name)
        return read_mesh(b)

    main = get(a)
    base_win = get(a + "_Win") if a + "_Win" in info["meshes"] else None
    return get, main, base_win


def visible_tiers(info, dest, get, main, base_win):
    """Resolve window and glass layers, including the intended cutouts for each LOD."""
    a = info["asset"]

    def parts(stem, body, win):
        extra = [
            get(stem + "_" + role)
            for role in ("Gls", "Gra", "Wat", "Wim")
            if stem + "_" + role in info["meshes"]
        ]
        return [body] + ([win] if win is not None else []) + extra

    for suffix in ("", "_LOD1", "_LOD2"):
        stem = a + suffix
        name = suffix[1:] if suffix else "Main"
        body = get(stem) if suffix else main
        win = (
            get(stem + "_Win")
            if suffix and stem + "_Win" in info["meshes"]
            else (base_win if not suffix else None)
        )
        if not suffix:
            yield suffix, stem, name, parts(a, main, base_win), base_win
        if suffix:
            texture = info["textures"][stem + "_BaseColor.png"]
            if texture["after"].get("clipped"):
                from cutouts import displayed

                with Image.open(dest / texture["path"]) as image:
                    body = displayed(body, texture, image)
            yield suffix, stem, name, parts(stem, body, win), win


def audit_asset(info, dest):
    a = info["asset"]
    get, main, base_win = tier_loader(info, dest)
    result = {
        "assembly_silhouettes": {},
        "body_silhouettes": {},
        "windows": {},
        "normal_maps": {},
        "observations": [],
    }
    notes = result["observations"]
    if info["kind"] == "building":
        result["placement"] = placement(
            a, main, [v["after"] for n, v in info["meshes"].items() if "_LOD1" not in n and "_LOD2" not in n]
        )
        pl = result["placement"]
        if not pl["terrain_contact"]:
            notes.append("grade")
        if max(pl.get("overhang_m", [0.0])) > 0.001:
            notes.append("named_lot_overhang")
        if pl["downward_ground_faces"]:
            notes.append("foundation")
    pivots = [m["after"]["pivot_m"] for m in info["meshes"].values()]
    result["pivot_range_m"] = np.ptp(pivots, axis=0).tolist()
    if max(result["pivot_range_m"]) > 1e-5:
        notes.append("pivot_mismatch")

    for suffix, stem, name, current, win in visible_tiers(info, dest, get, main, base_win):
        body = current[0]
        if not suffix:
            complete = current
        else:
            s = silhouette([main], [body])
            whole = s if len(complete) == len(current) == 1 else silhouette(complete, current)
            result["assembly_silhouettes"][name] = whole
            if whole["min_iou"] < (0.95 if name == "LOD1" else 0.85):
                notes.append("assembly_silhouette_" + name)
            result["body_silhouettes"][name] = s
            if s["min_iou"] < (0.95 if name == "LOD1" else 0.85):
                notes.append("silhouette_" + name)
        if win is not None:
            origins, rays = points(win, True)
            nearest = trace(body, origins, rays)
            stats = nearest.summary()
            front = front_support(body, origins, rays, nearest).summary()
            stats["front_within_3m"] = front["within_3m"]
            stats["front_max_depth_m"] = front["max_depth_m"]
            if front["within_3m"] < stats["probes"]:
                notes.append("window_front_gaps_" + name)
            if stats["hits"] < stats["probes"]:
                notes.append("open_window_rays_" + name)
            if stats["backfaces"]:
                notes.append("window_backfaces_" + name)
            if stats["hits"] > stats["within_3m"]:
                notes.append("deep_window_rays_" + name)
            if suffix and base_win is not None:
                mapping = room_mapping(base_win, win)
                stats["mapping"] = mapping
                if mapping["relation"] == "different":
                    check = room_registration(base_win, win)
                    mapping["registration"] = check
                    # Report the authored displacement along the surface normal
                    # separately from reassignment within the 25-room atlas.
                    if (
                        check["unmatched"] == 0
                        and not check["crossed_cells"]
                        and check["max_in_plane_m"] <= 0.003
                    ):
                        mapping["relation"] = "simplified_same_rooms"
                        notes.append("window_recess_" + name)
                    else:
                        notes.append("window_mapping_" + name)
            result["windows"][name] = stats
            del origins, rays, nearest
        tex = info["textures"][stem + "_Normal.png"]
        if tex["after"].get("negative_z"):
            usage = normal_usage(body, dest / tex["path"])
            result["normal_maps"][name] = usage
            if usage["inside_uv"]:
                notes.append("normal_samples_" + name)
    return result


def assess(evidence, output):
    data = parse((evidence / "build.json").read_bytes())
    from scope import validate_scope

    validate_scope(evidence, data)
    result = {}
    for asset, info in data["families"].items():
        rec = audit_asset(info, output)
        result[asset] = rec
        print(asset, rec["observations"], flush=True)
    (evidence / "assessment.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("evidence", type=Path)
    p.add_argument("output", type=Path)
    assess(**vars(p.parse_args()))
