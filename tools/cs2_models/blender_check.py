"""Offline Blender readback. Run from a separate Blender Python environment (-I -B).

Source scenes are copied by SHA-256 to a temporary directory first. No scripts,
external image searches, save handlers, game directories or network operations.
"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile


def configure(runtime):
    global bpy, np, require, parse, check_name, sha
    if runtime:
        root = runtime.resolve(strict=True)
        for env, folder in {
            "BLENDER_USER_CONFIG": "user-config",
            "BLENDER_USER_SCRIPTS": "user-scripts",
            "BLENDER_USER_DATAFILES": "user-data",
            "BLENDER_USER_EXTENSIONS": "user-extensions",
        }.items():
            os.environ[env] = str(root / folder)
        sys.path.insert(0, str(root))
    import bpy
    import numpy as np

    sys.path.append(str(Path(__file__).resolve().parent))
    from pack import require, parse, check_name, sha

    require(bpy.app.background and sys.flags.isolated, "Use python -I in a background Blender environment")
    reset()


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    prefs = bpy.context.preferences
    prefs.filepaths.use_scripts_auto_execute = False
    require(not prefs.filepaths.use_scripts_auto_execute, "Unsafe script settings")


def source_jobs(root, lfs, base, history):
    from pack import lfs_path

    if root.name == "Chicago":
        require(history and base, "Chicago historical directory and campus root are required")
        archive = parse((root / "archives.json").read_bytes())
        roots = {"original": base, "oct12": history / "oct12", "oct13": history / "oct13"}
        for key, h in archive["campus"]["scenes"].items():
            layer, rel = key.split("/", 1)
            yield key, h, roots[layer] / check_name(rel), "scene", None
        for row in parse((root / "november.json").read_bytes())["items"]:
            rel = check_name(row["source"])
            require(row["source_checked"], rel)
            yield "november/" + rel, row["scene_sha256"], history / "november" / rel, "scene", None
        for key, row in parse((root / "variants.json").read_bytes())["deltas"].items():
            if row["target"].endswith(".blend"):
                require(row["verified"] and len(row["after"]) == 64, key)
                yield (
                    "variant/" + key,
                    row["after"],
                    history / "variants" / (row["after"] + ".blend"),
                    "scene",
                    None,
                )
    else:
        catalog = parse((root / "source-inventory.json").read_bytes())
        require(not catalog["missing"], "Incomplete historic inventory")
        for rel, row in catalog["paths"].items():
            h = row["sha256"]
            if rel.lower().endswith(".blend"):
                require(row.get("verified"), rel)
                yield "lfs/" + rel, h, lfs_path(lfs, h), "scene", None
            elif row["storage"] == "lfs" and "review" in catalog["inspections"].get(h, {}):
                yield "diagnostic/" + rel, h, lfs_path(lfs, h), "diagnostic", None


def candidate_jobs(root, ready):
    data = parse((root / "build.json").read_bytes())
    require(data["scope_complete"] and not data["pending"], "Incomplete build")
    paths = set()
    for obj in data["families"].values():
        for name, row in obj["meshes"].items():
            rel = check_name(obj["directory"] + "/" + name + ".fbx")
            paths.add(rel)
            yield rel, row["output_sha256"], ready / rel, "candidate", row["after"]
    require(
        {
            p.relative_to(ready).as_posix()
            for p in ready.rglob("*")
            if p.is_file() and p.suffix.lower() == ".fbx"
        }
        == paths,
        "Unlisted FBX in build root",
    )


def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def read_source(path, mode, expected, assembly_digests=()):
    # Isolate relative image and library paths. Never save back to the archive.
    suffix = ".blend" if mode == "scene" else ".fbx"
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / ("checked" + suffix)
        blob = path.read_bytes()
        require(sha(blob) == expected, "Stale source copy")
        source.write_bytes(blob)
        del blob
        if mode == "scene":
            status = bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False, use_scripts=False)
        else:
            reset()
            status = bpy.ops.import_scene.fbx(
                filepath=str(source), use_image_search=False, use_custom_normals=True, use_anim=False
            )
        require(status == {"FINISHED"}, "Open failed")
        require(not bpy.context.preferences.filepaths.use_scripts_auto_execute, "Script setting changed")
        rows = []
        for o in bpy.data.objects:
            if o.type != "MESH":
                continue
            m = o.data
            arr = np.empty(len(m.vertices) * 3, np.float32)
            m.vertices.foreach_get("co", arr)
            require(np.isfinite(arr).all(), "Nonfinite source geometry")
            rows.append(
                dict(
                    object=o.name,
                    mesh=m.name,
                    vertices=len(m.vertices),
                    faces=len(m.polygons),
                    triangles=len(m.loop_triangles),
                    uv_sets=len(m.uv_layers),
                    materials=len(m.materials),
                    modifiers=len(o.modifiers),
                    hidden=bool(o.hide_render),
                )
            )
            if mode == "scene" and len(arr):
                matrix = np.asarray(o.matrix_world)
                p = arr.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
                up = p[:, [0, 2, 1]] * [1.0, 1.0, -1.0]
                rows[-1]["source_bounds_y_up"] = [up.min(0).round(6).tolist(), up.max(0).round(6).tolist()]
                rows[-1]["object_origin_y_up"] = (matrix[[0, 2, 1], 3] * [1.0, 1.0, -1.0]).round(6).tolist()
                rows[-1]["in_scene"] = o.name in bpy.context.scene.objects
                if "_" not in o.name and expected in assembly_digests:
                    samples = np.linspace(0, len(up) - 1, min(384, len(up)), dtype=int)
                    rows[-1]["landmarks_y_up"] = up[samples].round(6).tolist()
        require(bool(rows), "No mesh objects")
        return dict(
            file_version=list(bpy.data.version) if mode == "scene" else None,
            meshes=rows,
            linked_libraries=len(bpy.data.libraries),
            images=len(bpy.data.images),
            missing_library_count=sum(int(getattr(v, "is_missing", False)) for v in bpy.data.libraries),
        )


def validate_export(path, expected, point_check=False):
    from surfaces import attribute
    from static_fbx import parse_fbx

    status = bpy.ops.import_scene.fbx(
        filepath=str(path), use_image_search=False, use_custom_normals=True, use_anim=False
    )
    require(status == {"FINISHED"} and len(bpy.context.scene.objects) == 1, "FBX must contain one object")
    obj = bpy.context.scene.objects[0]
    require(obj.type == "MESH" and obj.name == expected["object"], "Blender object name")
    m = obj.data
    require(
        m.name == expected["mesh"] and [mat.name for mat in m.materials] == expected["materials"],
        "Blender names",
    )
    require(
        len(m.vertices) == expected["vertices"]
        and len(m.polygons) == len(m.loop_triangles) == expected["triangles"],
        "Blender topology changed",
    )
    require(
        len(m.uv_layers) == expected["uv_sets"] == 1 and m.has_custom_normals, "Missing UVs or custom normals"
    )
    doc, version = parse_fbx(path.read_bytes())
    geo = doc.one("Objects").one("Geometry")
    faces = geo.one("PolygonVertexIndex").array().reshape(-1, 3).copy()
    require((faces[:, 2] < 0).all() and (faces[:, :2] >= 0).all(), "Expected source triangles")
    faces[:, 2] = ~faces[:, 2]
    index = np.empty(len(m.loops), np.int32)
    m.loops.foreach_get("vertex_index", index)
    require(np.array_equal(index, faces.ravel()), "Blender changed corner order")
    uv = np.empty(len(index) * 2, np.float32)
    m.uv_layers[0].data.foreach_get("uv", uv)
    desired = attribute(geo, "UV", "UV", 2)
    tex_err = float(np.max(np.abs(desired - uv.reshape(-1, 2))))
    require(tex_err < 0.000001, "Blender changed UVs")
    vertices = np.empty(len(m.vertices) * 3, np.float32)
    m.vertices.foreach_get("co", vertices)
    matrix = np.asarray(obj.matrix_world)

    def y_up(a):
        return a[:, [0, 2, 1]] * [1.0, 1.0, -1.0]

    actual = y_up(vertices.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3])
    require(expected["axes"] == [0, 2, 4], "Unsupported camera axes")
    world = np.asarray(expected["world_linear"])
    target = geo.one("Vertices").array().reshape(-1, 3) @ world + expected["pivot_m"]
    err = float(np.max(np.abs(actual - target)))
    require(err < 0.0002, f"Blender world drift {err} m")
    normals = np.empty(len(index) * 3, np.float32)
    m.corner_normals.foreach_get("vector", normals)
    normals = y_up(normals.reshape(-1, 3) @ np.linalg.inv(matrix[:3, :3]))
    source = attribute(geo, "Normal", "Normals", 3) @ np.linalg.inv(world).T

    def normalize(a):
        return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1.0e-20)

    cosine = np.einsum("ij,ij->i", normalize(normals), normalize(source))
    triangles = actual[faces]
    face = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    facing = np.einsum("ij,ij->i", normalize(normals), normalize(face).repeat(3, axis=0))
    require(
        (facing > 0).all(), f"Back-facing corner in Blender min {facing.min()} count {(facing <= 0).sum()}"
    )
    require(np.isfinite(cosine).all(), "Invalid Blender normals")
    stats = dict(
        triangles=len(faces),
        vertices=len(m.vertices),
        version=version,
        corner_uv_error=tex_err,
        max_world_error_m=err,
        normal_min_cos=float(cosine.min()),
        min_corner_face_cos=float(facing.min()),
        changed_normals_1deg=int((cosine < np.cos(np.pi / 180)).sum()),
    )
    require(
        not stats["changed_normals_1deg"], f"Blender changed custom normals by more than one degree {stats}"
    )
    if m.name.endswith("_Win"):
        coords = uv.astype(np.float64).reshape(-1, 3, 2)
        stats["room_uv_identical_fp32"] = bool(
            np.array_equal(coords, desired.astype(np.float32).reshape(-1, 3, 2))
        )
        stats["room_min_uv_area"] = float(np.abs(np.linalg.det(coords[:, 1:] - coords[:, :1])).min() * 0.5)
        require(
            stats["room_uv_identical_fp32"] and stats["room_min_uv_area"] > 1.0e-14,
            "Different or collapsed window chart in Blender",
        )
    if m.name.endswith(("_Gls", "_Gra", "_Wat")):
        coords = uv.astype(np.float64).reshape(-1, 3, 2)
        shape = actual[faces]
        triangle = coords[:, 1:] - coords[:, 0:1]
        area = np.abs(np.linalg.det(triangle)) * 0.5
        require(area.min() > 1.0e-14, "Collapsed sheet UV after Blender import")
        differential = np.linalg.inv(triangle) @ (shape[:, 1:] - shape[:, 0:1])
        ratio = np.linalg.svd(differential, compute_uv=False)
        require(np.isfinite(ratio).all() and (ratio[:, 1] > 0).all(), "Blender sheet collapsed")
        stats["sheet_max_stretch"] = float((ratio[:, 0] / ratio[:, 1]).max())
        stats["sheet_uv_identical_fp32"] = bool(
            np.array_equal(coords, desired.astype(np.float32).reshape(-1, 3, 2))
        )
        stats["sheet_min_uv_area"] = float(area.min())
        require(stats["sheet_uv_identical_fp32"], "Unexpected float32 sheet UV change")
    if point_check:
        from point_review import risk

        values = np.empty(len(m.vertices) * 3, np.float32)
        m.vertex_normals.foreach_get("vector", values)
        point = y_up(values.reshape(-1, 3) @ np.linalg.inv(matrix[:3, :3]))
        stats["point_check"] = risk(normalize(point)[index], normalize(normals), normalize(face))
    # Use a fresh set of names on the next import. Never modify user files.
    bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    return stats


def run(runtime, evidence, lfs, base, history, ready, limit, redo):
    configure(runtime)
    stage = "readback" if ready else "sources"
    output = evidence / ("blender-" + stage + ".json")
    revision = parse((evidence / "inputs.json").read_bytes())["commit"]
    info = dict(project=evidence.name, revision=revision, stage=stage, blender=list(bpy.app.version))
    jobs = list(candidate_jobs(evidence, ready) if ready else source_jobs(evidence, lfs, base, history))
    paths = {rel: {"sha256": h, "type": mode} for rel, h, p, mode, _ in jobs}
    require(len(paths) == len(jobs), "Duplicate task")
    rows = {}
    if output.exists() and not redo:
        prior = parse(output.read_bytes())
        require(all(prior.get(k) == v for k, v in info.items()), "Different Blender readback environment")
        rows = {
            h: row for h, row in prior["results"].items() if "error" not in row and h in {j[1] for j in jobs}
        }
        if ready:
            sheets = {h for rel, h, *_ in jobs if rel.endswith(("_Gls.fbx", "_Gra.fbx", "_Wat.fbx"))}
            rooms = {h for rel, h, *_ in jobs if rel.endswith("_Win.fbx")}
            rows = {
                s: r
                for s, r in rows.items()
                if r.get("changed_normals_1deg") == 0
                and r.get("min_corner_face_cos", 0) > 0
                and (s not in sheets or r.get("sheet_uv_identical_fp32"))
                and (s not in rooms or r.get("room_uv_identical_fp32"))
            }
        # Refresh source inventories from older versions without assembly coordinates.
        scenes = {r["sha256"] for r in paths.values() if r["type"] == "scene"}
        rows = {
            s: row
            for s, row in rows.items()
            if s not in scenes or all(m["vertices"] == 0 or "source_bounds_y_up" in m for m in row["meshes"])
        }
    # An alignment sample can distinguish a translation from a half turn,
    # even where both transformations have identical bounding boxes.
    assembly_digests = set()
    if evidence.name == "Chicago" and not ready:
        from collections import defaultdict

        layers = defaultdict(set)
        for rel in parse((evidence / "inputs.json").read_bytes())["expected"]:
            path = Path(rel)
            if path.suffix == ".fbx" and "_" not in path.stem:
                layers[path.stem].add(rel)
        assembly_digests = {h for key, h, p, mode, expected in jobs if mode == "scene"}
        # read_source only samples scenes with multiple active buildings.
        rows = {
            s: row
            for s, row in rows.items()
            if s not in assembly_digests
            or len({m["object"] for m in row["meshes"]} & set(layers)) < 2
            or all(m["object"] not in layers or "landmarks_y_up" in m for m in row["meshes"])
        }
        assembly_digests -= set(rows)

    def save():
        failures = sum("error" in r for r in rows.values())
        missing = len({h for key, h, p, mode, expected in jobs} - set(rows))
        report = dict(
            **info,
            paths=paths,
            results=rows,
            failures=failures,
            pending=missing,
            complete=not (failures or missing),
            totals=dict(Counter(row["type"] for row in paths.values())),
        )
        scratch = output.with_suffix(".writing")
        scratch.write_text(
            json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf8"
        )
        scratch.replace(output)
        return report

    seen = 0
    for key, h, path, mode, expected in jobs:
        if os.name == "nt" and not str(path.absolute()).startswith("\\\\"):
            path = Path("\\\\?\\" + str(path.absolute()))
        require(digest(path) == h, "File changed " + key)
        if h in rows:
            continue
        if seen >= limit:
            break
        print(seen + 1, mode, h[:10], Path(key).name, flush=True)
        try:
            result = (
                validate_export(path, expected) if ready else read_source(path, mode, h, assembly_digests)
            )
            rows[h] = result
        except Exception as exc:
            import traceback

            traceback.print_exc()
            rows[h] = {"error": str(exc).splitlines()[0][:200] or type(exc).__name__}
            reset()
        seen += 1
        if seen % 8 == 0:
            save()
        if seen % 20 == 0:
            reset()
    data = save()
    print(
        "read", evidence.name, "distinct", len(rows), "pending", data["pending"], "errors", data["failures"]
    )
    if data["failures"]:
        raise SystemExit(2)
    if data["pending"]:
        raise SystemExit(12)


def verify_joints(runtime, evidence):
    """Independently re-import every optional variant, without touching Ready."""
    configure(runtime)
    source = evidence / "assembly-joins.json"
    book = parse(source.read_bytes())
    build = parse((evidence / "build.json").read_bytes())
    require(
        book["project"] == build["project"] == "Chicago"
        and book["revision"] == build["revision"]
        and book["assembly_sha256"] == digest(evidence / "assemblies.json"),
        "Changed assembly study",
    )
    option = evidence / "joint-options"
    checked = {}
    for key, g in book["groups"].items():
        for level, tier in g["layers"].items():
            for name, row in tier["edits"].items():
                stem = name + ("" if level == "Main" else level)
                info = build["families"][name]
                origin = info["meshes"][stem]
                path = check_name(key + "/" + row["path"])
                full = option / path
                require(
                    path not in checked
                    and row["path"] == info["directory"] + "/" + stem + ".fbx"
                    and row["before"] == origin["output_sha256"]
                    and digest(full) == row["after"]
                    and full.resolve() == full.absolute(),
                    "Changed joint source",
                )
                expected = dict(origin["after"], vertices=row["vertices"], triangles=row["triangles"])
                reset()
                stats = validate_export(full.resolve(), expected)
                checked[path] = dict(sha256=row["after"], **stats)
                print(len(checked), path, flush=True)
    require(
        checked
        and set(checked) == {p.relative_to(option).as_posix() for p in option.rglob("*") if p.is_file()},
        "Unlisted variant",
    )
    result = dict(
        revision=build["revision"], blender=list(bpy.app.version), study=digest(source), files=checked
    )
    out = evidence / "joint-readback.json"
    raw = (json.dumps(result, sort_keys=True, indent=2) + "\n").encode()
    if not out.exists():
        with out.open("xb") as fp:
            fp.write(raw)
    require(out.read_bytes() == raw, "Previous optional Blender proof differs")
    print("Joint FBX checked", len(checked))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("evidence", type=Path)
    for option in ("runtime", "lfs", "base", "history", "ready"):
        cli.add_argument("--" + option, type=Path)
    cli.add_argument("--limit", type=int, default=10000)
    cli.add_argument("--redo", action="store_true")
    cli.add_argument("--joints", action="store_true", help="Validate a complete placement-specific overlay")
    args = vars(cli.parse_args())
    if args.pop("joints"):
        if any(args[x] for x in ("lfs", "base", "history", "ready", "redo")):
            cli.error("Incompatible Blender mode")
        verify_joints(args["runtime"], args["evidence"])
    else:
        run(**args)
