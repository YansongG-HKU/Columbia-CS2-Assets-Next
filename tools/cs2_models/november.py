"""Verify the November alternate scenes and the separate geometry-only exports."""

import argparse
from collections import Counter
import json
from pathlib import Path, PurePosixPath
import ufbx
from geometry import evaluate, measure
from pack import Tree, parse, sha, ziprows, require
from textures import write_once

PREFIX = "candidates/20261118/"


def read_archive(tree, row, scene):
    name = PREFIX + "models/" + row["zip"] if scene else row["path"]
    if "parts" in row:
        parts = []
        for i, part in enumerate(row["parts"], start=1):
            require(part["name"] == PurePosixPath(name).name + f".part{i:02d}", "Unexpected segment")
            data = tree.read(name + f".part{i:02d}")
            require(len(data) == part["bytes"] and sha(data) == part["sha256"], part["name"])
            parts.append(data)
        data = b"".join(parts)
    else:
        data = tree.read(name)
    require(
        len(data) == row["zip_bytes" if scene else "size"]
        and sha(data) == row["zip_sha256" if scene else "sha256"],
        name,
    )
    files = list(ziprows(data))
    require(len(files) == 1, name)
    return files[0]


def inspect_fbx(content):
    scene = ufbx.load_memory(content, load_external_files=False, strict=True, ignore_animation=True)
    meshes = []
    for item in scene.meshes:
        mesh = evaluate(scene, item)
        report = measure(mesh, mesh.info["object"], deep=False)
        meshes.append(
            {
                key: report[key]
                for key in (
                    "mesh",
                    "object",
                    "triangles",
                    "vertices",
                    "degenerate",
                    "reversed_normals",
                    "zero_normals",
                    "zero_uv",
                    "uv_outside",
                    "axes",
                    "dimensions_m",
                    "digest",
                )
            }
        )
    return {
        "sha256": sha(content),
        "version": scene.metadata.version,
        "warnings": len(scene.metadata.warnings),
        "meshes": meshes,
    }


def verify(tree, output, include_blend):
    rows = parse(tree.read(PREFIX + "fbx_manifest.json"))
    sources = parse(tree.read(PREFIX + "manifest.json"))
    opened = parse(tree.read(PREFIX + "reopened.json"))
    require(len(rows) == len(sources) == len(opened) == 11, "Unexpected scene list")
    out = []
    for i, (row, source, old) in enumerate(zip(rows, sources, opened)):
        require(old["source"].endswith("/" + source["path"]), source["path"])
        name, data = read_archive(tree, row, False)
        require(name.lower().endswith(".fbx"), name)
        item = inspect_fbx(data)
        all_meshes = Counter((rec["name"], rec["triangles"]) for rec in old["meshes"])
        exported = Counter((mesh["object"], mesh["triangles"]) for mesh in item["meshes"])
        item.update(
            file=row["path"],
            archive_sha256=row["sha256"],
            coverage="scene" if i >= 8 else "selected_lods",
            source=source["path"],
            scene_sha256=source["sha256"],
            source_checked=False,
            historical_reopen_matches=not bool(exported - all_meshes),
            extra_or_different=[list(p) for p in (exported - all_meshes).elements()],
        )
        if include_blend:
            path, blob = read_archive(tree, source, True)
            require(path == source["path"] or path.endswith("/" + source["path"]), path)
            require(len(blob) == source["bytes"] and sha(blob) == source["sha256"], path)
            if output:
                write_once(output / source["path"], blob)
            item["source_checked"] = True
        print(
            PurePosixPath(name).name,
            len(exported),
            sum(t for _, t in exported.elements()),
            item["extra_or_different"],
            flush=True,
        )
        out.append(item)
    return {
        "revision": tree.revision,
        "scene_count": len(out),
        "scene_files_verified": include_blend,
        "purpose": "archival comparison only",
        "items": out,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("repo", type=Path)
    cli.add_argument("revision")
    cli.add_argument("evidence", type=Path)
    cli.add_argument("--fbx-only", action="store_true")
    cli.add_argument("--blend-dest", type=Path)
    args = cli.parse_args()
    with Tree(args.repo, args.revision) as tree:
        report = verify(tree, args.blend_dest, not args.fbx_only)
    (args.evidence / "november.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
