"""Cross-check input identity without embedding a working directory or raw models."""

import argparse
from collections import Counter
import json
from pathlib import Path
from pack import check_name, parse, require, sha
from scope import validate_scope


def collect(root):
    def record(name):
        return parse((root / (name + ".json")).read_bytes())

    active = record("inputs")
    recovery = record("recovery")
    archives = record("archives")
    variants = record("variants")
    build = record("build")
    project = build["project"]
    validate_scope(root, build)
    commit = active["commit"]
    require(archives["commit"] == recovery["commit"] == variants["active"] == commit, "Inconsistent inputs")
    require(
        not variants["pending"] and variants["summary"]["verified"] == variants["summary"]["patches"],
        "Missing historical evidence",
    )
    require(not recovery["unavailable"], "One or more required archives not available")
    excluded = {k for details in build["withheld"].values() for k in details["files"]}
    missing = set(active["pending"])
    files = {}
    for k, h in sorted(active["expected"].items()):
        folder = active["changes"].get(k, {}).get("folder", "reference")
        require(folder in ("reference", "separated"), "Unexpected source category")
        f = root / folder / check_name(k)
        require(f.resolve().is_relative_to(root.resolve()), "Unexpected input path")
        state = "selected"
        if k in missing:
            require(k in excluded and not f.exists(), "Input omission changed")
            state = "missing"
        else:
            require(f.is_file() and sha(f.read_bytes()) == h, "Source drift " + k)
            if k in excluded:
                state = "withheld"
        files[k] = dict(sha256=h, state=state, folder=folder)
    scenes = {}
    if project in {"Columbia", "Chicago", "Penn"}:
        old = record("blender-sources")
        require(
            old["project"] == project
            and old["revision"] == commit
            and old["complete"]
            and not old["failures"]
            and not old["pending"],
            "Incomplete source readback",
        )
        scenes = old["totals"]
    return dict(
        format="cs2-input-ledger-1",
        project=project,
        revision=commit,
        basis=active["origin"],
        source_complete=active["complete"],
        archives=len(recovery["archives"]),
        other_exports=archives["summary"],
        alternate_versions=variants["summary"],
        blender_source_counts=scenes,
        withheld=build["withheld"],
        selection=dict(Counter(v["state"] for v in files.values())),
        members=files,
    )


def write(root, path, check=False):
    data = collect(root)
    if check:
        require(parse(path.read_bytes()) == data, "Different ledger " + str(path))
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, sort_keys=True, ensure_ascii=False, indent=2)
            f.write("\n")
    print(data["project"], data["selection"], data["basis"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("path", type=Path)
    ap.add_argument("--check", action="store_true")
    write(**vars(ap.parse_args()))
