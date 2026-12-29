"""Tie the local historical Chicago tree to the two repository inventories. No writes to source."""

import argparse
import csv
import io
import os
import json
from pathlib import Path
import hashlib
import ufbx
from geometry import evaluate, measure
from pack import Tree, check_name


def inspect_model(path, stem=None):
    row = {}
    try:
        scene = ufbx.load_memory(
            path.read_bytes(), load_external_files=False, ignore_animation=True, strict=True
        )
        if len(scene.meshes) == 1:
            row["mesh"] = measure(evaluate(scene, scene.meshes[0]), stem or path.stem, deep=False)
        elif len(scene.meshes) > 1:
            row["assembly"] = [measure(evaluate(scene, m), m.name, deep=False) for m in scene.meshes]
        else:
            row["review"] = "No mesh"
        del scene
    except Exception as exc:
        row["review"] = str(exc).splitlines()[0][:180]
        # Keep the strict failure visible even when a permissive import works.
        try:
            scene = ufbx.load_memory(
                path.read_bytes(), load_external_files=False, ignore_animation=True, strict=False
            )
            row["diagnostic_only"] = [
                {
                    "name": m.name,
                    "faces": m.num_faces,
                    "triangles": m.num_triangles,
                    "vertices": m.num_vertices,
                }
                for m in scene.meshes
            ]
        except Exception as secondary:
            row["diagnostic_failure"] = str(secondary).splitlines()[0][:180]
    return row


def extended(path):
    name = str(path.absolute())
    if os.name == "nt" and not name.startswith("\\\\") and path.absolute().drive:
        return Path("\\\\?\\" + name)
    return Path(name)


def check(root, repo, revision, output):
    root = extended(root)
    with Tree(repo, revision) as t:

        def index(name):
            return {
                row["path"]: row["sha256"].lower()
                for row in csv.DictReader(io.StringIO(t.read(name).decode("utf-8-sig")))
            }

        old = index("ASSET_FILE_INDEX.csv")
        recent = index("ASSET_FILE_INDEX_20261013.csv")
    count = 0
    with output.open("w", encoding="utf-8") as file:
        for rel in sorted(set(old) | set(recent)):
            path = root / check_name(rel)
            row = {"path": rel}
            if path.is_file():
                with path.open("rb") as fp:
                    digest = hashlib.file_digest(fp, "sha256").hexdigest()
                row.update(sha256=digest, r1=digest == old.get(rel), oct13=digest == recent.get(rel))
                if path.suffix.lower() == ".fbx" and (row["r1"] or row["oct13"]):
                    row.update(inspect_model(path))
            else:
                row["absent"] = True
            file.write(json.dumps(row) + "\n")
            count += 1
            if count % 500 == 0:
                print(count, flush=True)
                file.flush()
    print(count, "records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("repo", type=Path)
    parser.add_argument("revision")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    check(**vars(args))
