"""Verify the two existing Chicago deltas without making two 3.5 GB tree copies.

Follows the C and L operations of the checked-in patch installers. A new layer
contains only changed bytes. All three dictionaries describe complete trees.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath as P
from zipfile import ZipFile
from pack import Tree, parse, require, sha, ziprows, check_paths
from historical import extended


def census(rows):
    rows = list(rows)
    check_paths(r["path"] for r in rows)
    require(all(r["path"].startswith("assets/") for r in rows), "Outside campus")
    return {r["path"]: (int(r["bytes"]), r["sha256"].lower()) for r in rows}


def table(tree, name):
    return census(csv.DictReader(io.StringIO(tree.read(name).decode("utf-8-sig"))))


def validate(path, identity):
    require(path.stat().st_size == identity[0], str(path))
    with path.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == identity[1], str(path))


def delta(tree, filename):
    pack = dict(ziprows(tree.read(filename)))
    (m,) = [parse(data) for n, data in pack.items() if n.endswith("/parts.json")]
    (index,) = [census(parse(data)) for n, data in pack.items() if n.endswith("/asset_manifest.json")]
    require(m["format"] == "campus-delta-parts-1" and len(m["parts"]) == m["part_count"], filename)
    archive = io.BytesIO()
    for row in m["parts"]:
        raw = tree.read(str(P(filename).parent / row["zip_file"]))
        require(sha(raw) == row["zip_sha256"], row["zip_file"])
        (b,) = [v for n, v in ziprows(raw) if n.endswith("/" + row["path"]) or n == row["path"]]
        require(sha(b) == row["sha256"] and len(b) == row["bytes"], "Patch chunk drift")
        archive.write(b)
    require(
        archive.tell() == m["delta_bytes"] and sha(archive.getbuffer()) == m["delta_sha256"], "Patch drift"
    )
    return archive, index


def apply(tree, filename, previous, paths, dest):
    archive, index = delta(tree, filename)
    copied = dict(paths)
    with ZipFile(archive) as patch:
        check_paths(patch.namelist())
        data = parse(patch.read("delta_manifest.json"))
        require(data["format"] == "campus-content-delta-1", "Unsupported patch")
        require(census(data["original_manifest"]) == previous, "Wrong patch baseline")
        require(census(data["output_manifest"]) == index, "Patch targets differ")
        changed = {n for n in index if previous.get(n) != index[n]}
        check_paths(row["path"] for row in data["patched_files"])
        require(changed == {row["path"] for row in data["patched_files"]}, "Change list mismatch")
        for row in data["patched_files"]:
            n = row["path"]
            target = dest / n
            require(target.resolve().is_relative_to(dest.resolve()), "Unsafe output")
            if not target.exists():
                target.parent.mkdir(exist_ok=True, parents=True)
                trial = target.with_name(target.name + ".writing")
                with trial.open("xb") as out:
                    for op in row["ops"]:
                        if op[0] == "L":
                            block = patch.read("literals/" + op[1])
                            require(sha(block) == op[1], "Literal digest mismatch")
                            out.write(block)
                        elif op[0] == "C":
                            _, name, offset, length = op
                            require(
                                0 <= offset <= previous[name][0]
                                and 0 <= length <= previous[name][0] - offset,
                                name,
                            )
                            with paths[name].open("rb") as src:
                                src.seek(offset)
                                while length:
                                    block = src.read(min(4 * 1024 * 1024, length))
                                    require(block, "Source truncated")
                                    length -= len(block)
                                    out.write(block)
                        else:
                            raise ValueError("Unknown patch operation")
                        require(out.tell() <= index[n][0], n)
                validate(trial, index[n])
                trial.rename(target)
            validate(target, index[n])
            copied[n] = target
    print(filename, len(changed), "changed", len(index), "total", flush=True)
    require(index.keys() == copied.keys(), "Overlay omitted a file")
    return index, copied


def run(tree, source, out, baseline=False):
    original = table(tree, "ASSET_FILE_INDEX.csv")
    final = table(tree, "ASSET_FILE_INDEX_20261013.csv")
    require(len(original) == 7854 and len(final) == 8032, "Unexpected source inventory")
    source = extended(source)
    out = extended(out)
    require(not out.resolve().is_relative_to(source.resolve()), "Choose a separate destination")
    out.mkdir(parents=True, exist_ok=True)
    paths = {n: source / n for n in original}
    for i, (n, identity) in enumerate(original.items(), 1):
        validate(paths[n], identity)
        if i % 1000 == 0:
            print(i, "base hashes", flush=True)
    print(len(original), "base hashes verified", flush=True)
    if baseline:
        return
    first, second = sorted(
        n for n in tree.entries if n.startswith("updates/20261013/") and n.endswith("_START_HERE.zip")
    )
    mid, paths = apply(tree, first, original, paths, out / "oct12")
    require(len(mid) == 7940, "Wrong intermediate layer")
    actual, paths = apply(tree, second, mid, paths, out / "oct13")
    require(actual == final, "Final index mismatch")
    from historical import inspect_model

    items = {}
    for n, p in paths.items():
        row = {
            "layer": "original" if p == source / n else p.relative_to(out).parts[0],
            "sha256": actual[n][1],
        }
        if n.lower().endswith(".fbx"):
            row.update(inspect_model(p))
        items[n] = row
    (out / "campus.json").write_text(json.dumps(items, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print("Verified", len(items), "members", sum(n.lower().endswith(".fbx") for n in items), "FBX")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("repo", type=Path)
    cli.add_argument("revision")
    cli.add_argument("base", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--baseline-only", action="store_true")
    args = cli.parse_args()
    with Tree(args.repo, args.revision) as tree:
        run(tree, args.base, args.out, args.baseline_only)
