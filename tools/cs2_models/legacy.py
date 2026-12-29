"""Check source paths and Git LFS identities separately from the active import set.

A historical export can represent a whole scene, more than one LOD, or just one
piece. A successful parse never makes it the selected input.
"""

import argparse
from collections import Counter
import json
from pathlib import Path, PurePosixPath as P
from pack import Tree, parse, require, sha, pointer, lfs_path
from historical import inspect_model


def audit(tree, evidence, store, partial=False):
    inputs = parse((evidence / "inputs.json").read_bytes())
    require(inputs["commit"] == tree.revision, "Different source revision")
    selected = {v for n, v in inputs["expected"].items() if n.endswith(".fbx")}
    catalog = {}
    exports = {}
    missing = []
    plain = Counter()
    # Read every repository source pointer, including raw models outside the
    # import tree, without invoking Git LFS checkout or its smudge filters.
    for name in sorted(tree.entries):
        ext = P(name).suffix.lower()
        if ext not in (".blend", ".fbx"):
            continue
        b = tree.read(name)
        info = pointer(b)
        if info is None:
            # These paths include model-qa and non-LFS exports. Active files
            # are checked by pipeline.py. Other revisions are read below.
            plain[ext] += 1
            digest = sha(b)
            if digest not in selected and ext == ".fbx":
                from november import inspect_fbx

                if digest not in exports:
                    try:
                        exports[digest] = inspect_fbx(b)
                    except Exception as exc:
                        exports[digest] = {"review": str(exc).splitlines()[0][:175]}
            catalog[name] = dict(storage="git", sha256=digest, bytes=len(b), matches_input=digest in selected)
            continue
        digest, size = info
        path = lfs_path(store, digest)
        row = dict(storage="lfs", sha256=digest, bytes=size, matches_input=digest in selected)
        catalog[name] = row
        if not path.is_file():
            missing.append(name)
            row["verified"] = False
            continue
        require(
            path.stat().st_size == size and sha(path.read_bytes()) == digest, f"Invalid LFS object {name}"
        )
        row["verified"] = True
        if ext == ".fbx" and digest not in exports:
            exports[digest] = inspect_model(path, P(name).stem)
        if len(catalog) % 100 == 0:
            print(len(catalog), "paths", len(exports), "historical FBX", flush=True)
    lfs = {n: v for n, v in catalog.items() if v["storage"] == "lfs"}
    summary = dict(
        lfs_names=len(lfs),
        lfs_objects=len({v["sha256"] for v in lfs.values()}),
        verified=sum(v["verified"] for v in lfs.values()),
        lfs_types=dict(Counter(P(n).suffix for n in lfs)),
        git_types=dict(plain),
        exports_read=len(exports),
        source_review=sum("review" in v for v in exports.values()),
        exact_input_names=sum(v["matches_input"] for v in catalog.values()),
    )
    result = dict(
        commit=tree.revision,
        scope="source models and archived exports",
        summary=summary,
        missing=missing,
        paths=catalog,
        inspections=exports,
    )
    name = "source-inventory.partial.json" if missing else "source-inventory.json"
    (evidence / name).write_text(
        json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(summary, ensure_ascii=False))
    require(not missing or partial, f"{len(missing)} source paths pending")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("repo", type=Path)
    cli.add_argument("revision")
    cli.add_argument("evidence", type=Path)
    cli.add_argument("lfs", type=Path)
    cli.add_argument("--partial", action="store_true")
    args = cli.parse_args()
    with Tree(args.repo, args.revision) as tree:
        audit(tree, args.evidence, args.lfs, args.partial)
