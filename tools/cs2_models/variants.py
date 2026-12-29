"""Recheck superseded and experimental files without promoting them into the import set."""

import argparse
from collections import Counter
import io
import json
from pathlib import Path, PurePosixPath as P
import numpy as np
from PIL import Image
from replay import decode

from pack import Tree, parse, require, sha, check_name, lfs_path
from pack import ziprows
from historical import extended
from november import inspect_fbx
from textures import write_once

# Separate historical refs. None of these commits replaces the active model branch.
HISTORY = {
    "Chicago": ["d16f575c", "b76da00c"],
    "Columbia": ["66389e91"],
    "Penn": ["0afdaf33"],
    "Next": ["50dee824"],
    "Skybridge": ["045e21e1", "06dde3e8", "a9670e4f", "ba8229e2"],
}


def walk(obj):
    if isinstance(obj, list):
        for value in obj:
            yield from walk(value)
    elif isinstance(obj, dict):
        if any(isinstance(obj.get(k), str) and obj[k].endswith(".zst") for k in ("patch", "delta")):
            yield obj
        for value in obj.values():
            yield from walk(value)


def load_bases(base, lfs, history, campus):
    local = {}
    if history:
        report = parse((history / "campus.json").read_bytes())
        for path, row in report.items():
            layer = row["layer"]
            require(layer in ("original", "oct12", "oct13"), "Unknown historical layer")
            root = campus if layer == "original" else history / layer
            local[row["sha256"]] = extended(root / check_name(path))
        november = parse((base / "november.json").read_bytes())
        require(november["scene_files_verified"], "Unverified alternate scenes")
        for row in november["items"]:
            local[row["scene_sha256"]] = extended(history / "november" / check_name(row["source"]))
    inputs = parse((base / "inputs.json").read_bytes())
    for path, h in inputs["expected"].items():
        loc = base / inputs["changes"].get(path, {}).get("folder", "reference") / check_name(path)
        if loc.is_file():
            local[h] = loc

    def lookup(h):
        path = local.get(h)
        if path is None and base.name == "Penn":
            candidate = base / "prior-roof" / check_name(h)
            if candidate.is_file():
                path = candidate
        if path is None and history is not None:
            candidate = history / "variants" / (h + ".blend")
            if candidate.is_file():
                path = candidate
        if path is None:
            path = lfs_path(lfs, h)
        if not path.is_file():
            return None
        b = path.read_bytes()
        require(sha(b) == h, f"Unexpected historical source {h}")
        return b

    return lookup


def inspect_blobs(doc, tree, paths, bases, archive_dir):
    patches = {}
    images = {}
    lookup = doc["pending"]

    def inspect(name, data):
        h = sha(data)
        doc["independent_files"][name] = h
        if name.lower().endswith(".fbx") and h not in doc["models"]:
            doc["models"][h] = inspect_fbx(data)
        if name.lower().endswith(".obj"):
            lines = data.splitlines()
            counts = Counter(len(s.split()) - 1 for s in lines if s.startswith(b"f "))
            require(not counts or min(counts) >= 3, name)
            doc["references"][name] = {
                "vertices": sum(s.startswith(b"v ") for s in lines),
                "faces": sum(counts.values()),
                "triangles": sum((k - 2) * n for k, n in counts.items()),
            }

    for name in sorted(paths):
        if name.endswith(".zst"):
            blob = tree.read(name)
            patches[name] = blob
        elif name.endswith((".fbx", ".obj")):
            inspect(name, tree.read(name))
        elif name.endswith(".zip") and name.startswith(("candidates/", "_offline-import/")):
            blob = tree.read(name)
            doc["archives"][name] = sha(blob)
            for sub, raw in ziprows(blob):
                if sub.endswith(".zst"):
                    key = (P(name).parent / sub).as_posix()
                    require(key not in patches, key)
                    patches[key] = raw
                elif sub.lower().endswith((".fbx", ".obj")):
                    inspect(name + "!" + sub, raw)
                elif sub.endswith((".rgba", ".u32le", ".bin")):
                    images[name, sub] = raw

    jobs = {}
    for path in sorted(paths):
        if not path.startswith("candidates/") or not path.endswith("/manifest.json"):
            continue
        data = parse(tree.read(path).decode("utf-8-sig"))
        folder = P(path).parent
        for row in walk(data):
            file = row.get("patch", row.get("delta"))
            name = str(folder / file)
            require(name in patches and name not in jobs, name)
            require(sha(patches[name]) == row.get("patch_sha256", row.get("delta_sha256")), name)
            target = row.get("candidate") or row.get("source") or row.get("name") or P(file).stem
            jobs[name] = dict(
                target=target,
                before=row.get("before_sha256", row.get("source_sha256")),
                after=row.get("after_sha256", row.get("candidate_sha256")),
                size=row.get(
                    "bytes", row.get("result_bytes", row.get("candidate_bytes", row.get("after_bytes")))
                ),
            )
        if isinstance(data, dict) and "tile_archive_sha256" in data:
            row = data["fbx"]
            pieces = []
            for part in row["patch"]:
                payload = tree.read(str(folder / part["file"]))
                require(sha(payload) == part["sha256"], part["file"])
                pieces.append(payload)
            key = str(folder / "mesh.zst")
            patches[key] = b"".join(pieces)
            jobs[key] = dict(
                target=row["output"],
                before=row["input_sha256"],
                after=row["output_sha256"],
                size=row["bytes"],
            )
            archive = str(folder / "roi.zip")
            require(doc["archives"][archive] == data["tile_archive_sha256"], archive)
            x0, y0, x1, y1 = data["box"]
            for row in data["textures"]:
                name = str(folder / row["output"])
                inp = bases(row["input_sha256"])
                if inp is None:
                    lookup[name] = row["input_sha256"]
                    continue
                with Image.open(io.BytesIO(inp)) as im:
                    rgba = im.convert("RGBA")
                    if row["tile"]:
                        payload = images[archive, row["tile"]]
                        require(sha(payload) == row["tile_sha256"], row["tile"])
                        rgba.paste(Image.frombytes("RGBA", (x1 - x0, y1 - y0), payload), (x0, y0, x1, y1))
                    digest = sha(rgba.tobytes())
                    require(digest == row["output_rgba_sha256"], name)
                    doc["atlas_pixels"][name] = digest
        if (
            isinstance(data, dict)
            and {"inputs_sha256", "target_texels", "maps", "archive_sha256"} <= data.keys()
        ):
            archive = str(folder / "slate-texels.zip")
            require(doc["archives"][archive] == data["archive_sha256"], archive)
            tiles = dict(ziprows(tree.read(archive)))
            ids = np.frombuffer(tiles["indices.u32le"], dtype="<u4")
            require(
                len(ids) == data["target_texels"] and (ids[:-1] < ids[1:]).all() and ids.max() < 1024**2,
                archive,
            )
            for key, row in data["maps"].items():
                name = str(folder / key)
                digest = data["inputs_sha256"][key]
                inp = bases(digest)
                if inp is None:
                    lookup[name] = digest
                    continue
                with Image.open(io.BytesIO(inp)) as im:
                    require(im.size == (1024, 1024), name)
                    rgba = np.array(im.convert("RGBA")).reshape(-1, 4)
                    rgba[ids] = np.frombuffer(tiles[row["patch"]], dtype=np.uint8).reshape(len(ids), 4)
                    digest = sha(rgba.tobytes())
                    require(digest == row["output_rgba_sha256"], name)
                    doc["atlas_pixels"][name] = digest
    require(patches.keys() == jobs.keys(), f"Patch list drift {sorted(patches.keys() - jobs.keys())[:4]}")
    # Some assemblies are based on the material repair, which in turn
    # requires a November scene. Never substitute an October file by stem.
    outputs = {j["after"] for j in jobs.values()}
    for name, row in sorted(jobs.items(), key=lambda x: x[1]["before"] in outputs):
        row["patch_sha256"] = sha(patches[name])
        row["verified"] = False
        doc["deltas"][name] = row
        inp = bases(row["before"])
        if inp is None:
            lookup[name] = row["before"]
            continue
        data = decode(inp, patches[name], row["size"], row["after"])
        row["verified"] = True
        ext = P(row["target"]).suffix.lower()
        if ext == ".fbx":
            if row["after"] not in doc["models"]:
                doc["models"][row["after"]] = inspect_fbx(data)
        elif ext == ".blend":
            if archive_dir is not None:
                write_once(archive_dir / "variants" / (row["after"] + ".blend"), data)
        else:
            require(ext == ".png", row["target"])
            with Image.open(io.BytesIO(data)) as image:
                image.verify()


def audit(repo, evidence, store, history=None, campus=None):
    name = evidence.name
    active = parse((evidence / "inputs.json").read_bytes())["commit"]
    hashes = set(Tree(repo, active).entries.values())
    doc = dict(
        active=active,
        refs=[],
        deltas={},
        models={},
        pending={},
        archives={},
        references={},
        atlas_pixels={},
        independent_files={},
    )
    bases = load_bases(evidence, store, history, campus)
    for rev in HISTORY[name]:
        with Tree(repo, rev) as tree:
            doc["refs"].append(tree.revision)
            names = [n for n, h in tree.entries.items() if h not in hashes]
            if name == "Chicago" and rev == "d16f575c":
                names = sorted(set(names) | {n for n in tree.entries if n.endswith(".zst")})
            inspect_blobs(doc, tree, names, bases, history)
    doc["summary"] = dict(
        patches=len(doc["deltas"]),
        verified=sum(row["verified"] for row in doc["deltas"].values()),
        alternate_mesh_files=len(doc["models"]),
        other_obj=len(doc["references"]),
        pending=len(doc["pending"]),
        atlas_checks=len(doc["atlas_pixels"]),
    )
    fn = "variants.partial.json" if doc["pending"] else "variants.json"
    (evidence / fn).write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf8")
    print(name, doc["summary"], flush=True)
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("store", type=Path)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--campus", type=Path)
    args = parser.parse_args()
    if audit(**vars(args))["pending"]:
        raise SystemExit(2)
