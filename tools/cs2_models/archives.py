"""Inventory archived geometry by content. No alternate is an export replacement."""

import argparse
import json
from pathlib import Path
from pack import Tree, parse, require, check_name, sha, pointer, load_lfs, bundles, ziprows
from november import inspect_fbx


def archived(tree, evidence, store, supplement):
    active = parse((evidence / "inputs.json").read_bytes())
    require(active["commit"] == tree.revision, "Unexpected pinned revision")
    catalog = parse((evidence / "catalog.json").read_bytes())
    selected = set(active["expected"].values())
    other = {n: h for n, h in catalog.items() if n.lower().endswith(".fbx") and h not in selected}
    parts = dict(bundles(tree.entries))
    archives = parse((evidence / "recovery.json").read_bytes())["archives"]
    exports = {}

    def inspect(path, b):
        require(sha(b) == other[path], path)
        if other[path] not in exports:
            exports[other[path]] = inspect_fbx(b)

    def nested(path, data):
        if path.endswith(".zip"):
            require(sha(data) == archives[path], path)
            for n, b in ziprows(data):
                name = path + "!" + n
                if name in other or any(k.startswith(name + "!") for k in other):
                    nested(name, b)
        else:
            inspect(path, data)

    for origin in sorted({k.split("!")[0] for k in other}):
        if origin.startswith("supplement/"):
            require(supplement is not None, "Re-use the same supplemental archive root")
            content = (supplement / check_name(origin.removeprefix("supplement/"))).read_bytes()
        else:
            content = b"".join(tree.read(key) for key in parts[origin])
            info = pointer(content)
            if info:
                content = load_lfs(store, *info)
                require(content is not None, origin)
        nested(origin, content)
    require(set(exports) == set(other.values()), "Incomplete archived export readback")
    return dict(
        commit=tree.revision,
        other_exports=other,
        models=exports,
        summary={"other_export_paths": len(other), "distinct_exports": len(exports)},
    )


def campus(tree, history, base):
    from campus_layers import table, delta, validate
    from historical import extended

    first, second = sorted(
        n for n in tree.entries if n.startswith("updates/20261013/") and n.endswith("_START_HERE.zip")
    )
    original = table(tree, "ASSET_FILE_INDEX.csv")
    _, mid = delta(tree, first)
    final = table(tree, "ASSET_FILE_INDEX_20261013.csv")
    merged = parse((history / "campus.json").read_bytes())
    require(
        set(final) == set(merged) and all(v[1] == merged[n]["sha256"] for n, v in final.items()),
        "Campus manifest drift",
    )
    old = {}
    models = {}
    blend = {}
    roots = {
        "original": extended(base),
        "oct12": extended(history / "oct12"),
        "oct13": extended(history / "oct13"),
    }
    for layer, manifest, previous in (
        ("original", original, {}),
        ("oct12", mid, original),
        ("oct13", final, mid),
    ):
        for n, (size, h) in manifest.items():
            if n in previous and previous[n][1] == h or not n.lower().endswith((".blend", ".fbx")):
                continue
            path = roots[layer] / check_name(n)
            validate(path, (size, h))
            key = layer + "/" + n
            current = final[n][1] == h
            if n.lower().endswith(".blend"):
                blend[key] = h
            elif not current:
                old[key] = h
                if h not in models:
                    models[h] = inspect_fbx(path.read_bytes())
    return dict(
        scenes=blend,
        prior_paths=old,
        prior_meshes=models,
        layers={k: sum(v.startswith(k + "/") for v in blend) for k in roots},
        final_paths=sum(k.endswith(".fbx") for k in final),
    )


def run(repo, evidence, store, supplement=None, base=None, history=None):
    revision = parse((evidence / "inputs.json").read_bytes())["commit"]
    with Tree(repo, revision) as tree:
        data = archived(tree, evidence, store, supplement)
        if base:
            require(history is not None and evidence.name == "Chicago", "Campus layer arguments")
            prior = campus(tree, history, base)
            data["campus"] = prior
            data["summary"].update(
                historical_scenes=len(prior["scenes"]),
                historical_fbx=prior["final_paths"],
                superseded_fbx=len(prior["prior_paths"]),
            )
    (evidence / "archives.json").write_text(
        json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf8"
    )
    print(evidence.name, data["summary"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("repo", "evidence", "store"):
        parser.add_argument(name, type=Path)
    for name in ("supplement", "base", "history"):
        parser.add_argument("--" + name, type=Path)
    run(**vars(parser.parse_args()))
