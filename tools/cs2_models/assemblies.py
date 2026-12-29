"""Measure assembly placement from read-only Blender sources in the FBX Y-up frame."""

from dataclasses import replace
import argparse
import itertools
from pathlib import Path
import json

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from cutouts import displayed
from geometry import read_mesh
from pack import require, parse, sha
from preview import view

from assembly_points import scenes


def turn(q):
    """Row-vector yaw in quarter turns around the vertical."""
    s, c = round(np.sin(q * np.pi / 2)), round(np.cos(q * np.pi / 2))
    return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]], float)


def match(source, vertices):
    points = np.array(source["landmarks_y_up"])
    box = np.array(source["source_bounds_y_up"])
    require(len(points) > 0 and len(vertices) > 0, "Empty alignment sample")
    tree = cKDTree(vertices)
    best = None
    for j in (0, 1, 2, 3):
        rot = turn(j)
        corners = vertices @ rot
        bounds = np.array([corners.min(0), corners.max(0)])
        offsets = box - bounds
        starts = [offsets.mean(0), *offsets, np.array(source["object_origin_y_up"]), np.zeros(3)]
        for initial in starts:
            delta = initial.copy()
            for step in range(6):
                dist, idx = tree.query((points - delta) @ rot.T)
                error = points - corners[idx]
                inliers = dist < 0.001
                score = (int(inliers.sum()), -float(np.median(dist)), -float(dist.mean()), -j)
                if best is None or score > best[0]:
                    best = score, j, delta.copy(), dist.copy(), np.abs(offsets - delta)
                if inliers.all():
                    break
                new = np.median(
                    error[inliers if inliers.mean() > 0.6 else dist <= np.quantile(dist, 0.75)], axis=0
                )
                if np.max(np.abs(new - delta)) < 1.0e-7:
                    break
                delta = new
            if inliers.all():
                break
        if inliers.all():
            break
    score, yaw, delta, dist, bounds = best
    delta[np.abs(delta) < 0.0001] = 0
    return dict(
        quarter_turns=yaw,
        offset_m=delta.round(6).tolist(),
        points=len(points),
        matched=score[0],
        max_error_m=round(float(dist.max()), 6),
        bounds_error_m=round(float(bounds.max()), 6),
        in_scene=source["in_scene"],
        compatible=bool(score[0] >= 0.95 * len(points) and source["in_scene"]),
    )


def surface_fit(coords, distances, parts, rotation, offset):
    """Upper bound on scene-vertex to exported main surface distance.

    A matching FBX vertex is already a witness. For unmatched points a
    triangulated wall, native window or glass sheet may still contain the
    exact position. Prune with a necessary AABB test before the exact closest
    point query. This test is deliberately one-way.
    """
    from trimesh.triangles import closest_point

    tol = 0.001
    unmatched = np.flatnonzero(distances >= tol)
    gap = distances.copy()
    if unmatched.size:
        tri = np.vstack([(m.position @ rotation + offset)[m.indices[m.triangles()]] for m in parts])
        low, high = tri.min(1), tri.max(1)
        for j in unmatched:
            point = coords[j]
            # Start with a 1 mm box. Widen to the nearest known vertex
            # distance only if the first search cannot prove a close fit.
            for radius in (tol, distances[j] + 1.0e-7):
                keep = (low[:, 0] <= point[0] + radius) & (high[:, 0] >= point[0] - radius)
                for axis in (1, 2):
                    keep &= (low[:, axis] <= point[axis] + radius) & (high[:, axis] >= point[axis] - radius)
                if keep.any():
                    q = closest_point(tri[keep], np.tile(point, (int(keep.sum()), 1)))
                    gap[j] = min(gap[j], np.linalg.norm(q - point, axis=1).min())
                if gap[j] < tol:
                    break
    return dict(
        surface_matched=int((gap < tol).sum()),
        projected_vertices=int(unmatched.size),
        residual_indices=np.flatnonzero(gap >= tol).tolist(),
        surface_gap_bound_m=float(np.ceil(gap.max() * 1.0e8) * 1.0e-8),
    )


def inspect_member(source, coords, parts):
    vertices = np.vstack([part.position for part in parts])
    result = match(source, vertices)
    require(len(coords) > 0 and np.isfinite(coords).all(), "Invalid assembly coordinates")
    rotation = turn(result["quarter_turns"])
    offset = result["offset_m"]
    rotated = vertices @ rotation + offset
    distances, closest = cKDTree(rotated).query(coords)
    inliers = distances < 0.001
    result.update(
        sample_points=result["points"],
        sample_matched=result["matched"],
        points=len(coords),
        matched=int(inliers.sum()),
        shader_matches=int((inliers & (closest >= len(parts[0].position))).sum()),
        max_error_m=round(float(distances.max()), 6),
        p95_error_m=round(float(np.quantile(distances, 0.95)), 6),
    )
    result.update(surface_fit(coords, distances, parts, rotation, offset))
    result["bounds_review"] = result["bounds_error_m"] >= 0.002
    result["vertex_review"] = bool(inliers.mean() < 0.95)
    result["compatible"] = bool(result["in_scene"] and result["surface_matched"] == result["points"])
    return result


def choose_study(groups):
    """Select a whole study. Never mix transforms or rescale assets to fit.

    Keep the original lineage preference for exact ties. Include every
    superseded measurement so apparent gains cannot hide a revision mismatch.
    """

    def penalty(group):
        rows = list(group["members"].values())
        return (
            sum(not v["in_scene"] for v in rows),
            sum(v["points"] - v["surface_matched"] for v in rows),
            max(v["surface_gap_bound_m"] if not v["compatible"] else 0.0 for v in rows),
        )

    default = groups[0]["sha256"]
    sequence = sorted(groups, key=penalty)
    main = sequence[0]
    main["lineage_preference"] = default
    main["other_studies"] = sequence[1:]
    main["alternative_placement"] = any(
        v["quarter_turns"] != main["members"][k]["quarter_turns"]
        or np.max(np.abs(np.array(v["offset_m"]) - main["members"][k]["offset_m"])) >= 0.001
        for other in sequence[1:]
        for k, v in other["members"].items()
    )
    return main


def index(evidence, ready=None):
    # Fit on survey points. Then check every referenced main vertex from
    # every scene revision, including standalone window and glass layers.
    versions = scenes(evidence)
    expected = parse((evidence / "inputs.json").read_bytes())["expected"]
    staged = parse((evidence / "build.json").read_bytes())["families"]
    hashes = parse((evidence / "scene-points" / "checksums.json").read_bytes())
    require(set(hashes) == {g["sha256"] for rows in versions.values() for g in rows}, "Scene point index")
    results = {}
    cache = {}
    for key, groups in versions.items():
        for group in groups:
            archive = evidence / "scene-points" / (group["sha256"] + ".npz")
            require(sha(archive.read_bytes()) == hashes[group["sha256"]], "Stale scene points")
            with np.load(archive, allow_pickle=False) as points:
                require(set(points.files) == set(group["members"]), "Scene point set mismatch")
                for asset, source in group["members"].items():
                    model = staged[asset]
                    coords = points[asset]
                    arrays = sha(coords.tobytes())
                    identity = (asset, arrays, sha(json.dumps(source, sort_keys=True).encode()))
                    if identity not in cache:
                        parts = []
                        for n, record in model["meshes"].items():
                            if "_LOD" in n:
                                continue
                            path = model["directory"] + "/" + n + ".fbx"
                            if ready is None:
                                raw = (evidence / "reference" / path).read_bytes()
                                require(sha(raw) == expected[path] == record["input_sha256"], n)
                            else:
                                raw = (ready / path).read_bytes()
                                require(sha(raw) == record["output_sha256"], n)
                            parts.append((n != asset, read_mesh(raw)))
                        ordered = [m for _, m in sorted(parts, key=lambda pair: pair[0])]
                        require(ordered and any(not role for role, m in parts), asset)
                        cache[identity] = inspect_member(source, coords, ordered)
                    group["members"][asset] = dict(cache[identity], coordinates_sha256=arrays)
            group["compatible"] = all(v["compatible"] for v in group["members"].values())
            group["bounds_review"] = any(v["bounds_review"] for v in group["members"].values())
            group["common_origin"] = all(
                v["offset_m"] == [0, 0, 0] and not v["quarter_turns"] for v in group["members"].values()
            )
        results[key] = choose_study(groups)
    return results


def shared_edges(mesh, z, tolerance=0.0002):
    """Length of actual FBX edges in the section plane, avoiding duplicate edges."""
    import shapely

    tri = mesh.position[mesh.indices[mesh.triangles()]]
    xyz = np.stack((tri, np.roll(tri, -1, axis=1)), axis=2).reshape(-1, 2, 3)
    on_plane = np.all(np.abs(xyz[:, :, 2] - z) < tolerance, axis=1)
    points = xyz[on_plane, :, :2].round(4)
    return shapely.union_all(shapely.linestrings(points))


def contacts(bodies):
    """Compare the two ends of each authored connection without adding a cap."""
    result = []
    for a, b, z in [
        ("BeecherHall", "GreenHall", -32.9),
        ("GreenHall", "KellyHall", 7.3),
        ("KellyHall", "FosterHall", 32.9),
    ]:
        left, right = (bodies[n] for n in (a, b))
        cut = shared_edges(left, z)
        join = shared_edges(right, z)
        span = [float(left.position[:, 2].max()), float(right.position[:, 2].min())]
        result.append(
            dict(
                buildings=[a, b],
                plane_z_m=z,
                end_bounds_z_m=span,
                axial_gap_m=round(span[1] - span[0], 6),
                edge_lengths_m=[round(cut.length, 4), round(join.length, 4)],
                opposing_edges_within_2cm_m=[
                    round(cut.intersection(join.buffer(0.02)).length, 4),
                    round(join.intersection(cut.buffer(0.02)).length, 4),
                ],
            )
        )
    return result


def offset(position, level):
    """Placement ledger uses Main, _LOD1, _LOD2. Keep sub-micrometre differences."""
    require(level in ("", "_LOD1", "_LOD2"), "Unknown placement level")
    by_level = position.get("level_offsets")
    if by_level is None:
        xyz = position["offset_m"]
    else:
        require(set(by_level) == {"Main", "_LOD1", "_LOD2"}, "Missing placement tier")
        xyz = by_level[level or "Main"]
    v = np.asarray(xyz, dtype=float)
    require(v.shape == (3,) and np.isfinite(v).all(), "Invalid placement offset")
    return v


def assemble(group, data, root, level):
    items = []
    colors = []
    bodies = {}
    tasks = (
        group["members"].items()
        if "members" in group
        else [(row["asset"], row) for row in group["instances"]]
    )
    for name, position in tasks:
        rot = turn(position["quarter_turns"])
        shift = offset(position, level)
        info = data[name]
        source = root / info["directory"]
        stem = name + level
        record = info["textures"][stem + "_BaseColor.png"]
        texture = root / record["path"]
        require(sha(texture.read_bytes()) == record["output_sha256"], str(texture))
        with Image.open(texture) as image:
            for role in ("", "Win", "Gls", "Wim", "Wat", "Gra"):
                key = stem + ("_" + role if role else "")
                if key not in info["meshes"]:
                    continue
                fb = (source / (key + ".fbx")).read_bytes()
                require(sha(fb) == info["meshes"][key]["output_sha256"], key)
                m = read_mesh(fb)
                if not role:
                    m = displayed(m, record, image)
                placed = replace(m, position=m.position @ rot + shift, normal=m.normal @ rot)
                if not role:
                    bodies[position.get("id", name)] = placed
                items.append((role, placed))
                colors.append(None if role else np.asarray(image.convert("RGB")))
    return items, colors, bodies


def render(group, name, output, data, root, res=1280):
    pictures = group["images"] = {}
    for i, level in enumerate(("", "_LOD1", "_LOD2")):
        items, colors, bodies = assemble(group, data, root, level)
        if not i:
            lo = np.min([m.position.min(0) for tag, m in items], axis=0)
            hi = np.max([m.position.max(0) for tag, m in items], axis=0)
            ref = np.array(list(itertools.product(*zip(lo, hi))))
            group["bounds_m"] = [lo.round(5).tolist(), hi.round(5).tolist()]
            reference = [replace(m, normal=None, uv=None) for role, m in items]
            group["silhouettes"] = {}
            angle = -65 if (hi - lo)[2] > (hi - lo)[0] else -25
        if i:
            from assessment import silhouette

            group["silhouettes"][level[1:]] = silhouette(reference, [m for tag, m in items])
        if "instances" in group:
            from bridge_assembly import probe_attachments

            probe_attachments(group, level[1:] or "Main", bodies)
        if name == "WomensQuadrangle":
            group.setdefault("connections", {})[level[1:] or "Main"] = contacts(bodies)
        for v, rotation in (("A", angle), ("B", angle + 180)):
            pic = view(items, ref, colors, rotation, res)
            fn = f"Group-{name}-{i}{v}.webp"
            path = output / fn
            pic.save(path, "WEBP", quality=93, method=4)
            with Image.open(path) as check:
                check.load()
                require(check.size == (res // 2, res // 2), "Assembly preview")
            pictures[fn] = sha(path.read_bytes())
        del items, bodies, colors


def run(evidence, root, output):
    from scope import validate_scope

    src = parse((evidence / "build.json").read_bytes())
    validate_scope(evidence, src)
    require(src["project"] == "Chicago", "Only Chicago has these source scenes")
    groups = index(evidence, root)
    output.mkdir(exist_ok=True, parents=True)
    for name, group in groups.items():
        render(group, name, output, src["families"], root)
        print(name, len(group["members"]), group["common_origin"], group["compatible"], flush=True)
    from assembly_offsets import record, contextualize

    residuals = record(evidence, root, groups, src)
    result = dict(
        revision=src["revision"],
        groups=groups,
        residuals=residuals,
        build_sha256=sha((evidence / "build.json").read_bytes()),
    )
    result["residual_context"] = contextualize(evidence, root, result, src)
    (evidence / "assemblies.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for parameter in ("evidence", "root", "output"):
        parser.add_argument(parameter, type=Path)
    run(**vars(parser.parse_args()))
