"""Inspect pinned, independent model experiments without overlaying any of them on Ready.

Each object comes from a read-only Git tree or a recorded source digest. Outputs
are facts about decoded historical versions, not additional install candidates.
"""

import argparse
from collections import Counter
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path, PurePosixPath

from PIL import Image

from geometry import read_mesh, measure
from pack import parse, require, sha, check_name, Tree
from sibling_data import decode_alt, portable, unpack
from textures import write_once

TIPS = {
    "Chicago": "9dc98ecb259ab99bedd6343eea9fede49e6ab8da",
    "Penn": "e2fb8b1c82a0d0b981a6f6c6dbe905dc5e17d157",
    "Columbia": "f81afd2586bc3e09ab13909491bea7f7f8b005b1",
}
PORTABLE = "5434040ef384c4aa4258e3028c03aa3b13fd28c5"
PACKS = {"Chicago": 88, "Columbia": 19, "Penn": 46}
EARL = "candidates/20261227-earl-hall-entrance-options/long-stair/"
PENN = "candidates/20261226-penn-native-uv/"


def plan(tree, p, visit=None):
    allparts = {k for k in tree.entries if k.startswith("candidates/2026122") and k.endswith(".zst")}
    rows = {}

    def add(k, name, payload, before, after, codec, packed=None, size=None):
        require(k in allparts and k not in rows and after != before, "Unexpected patch " + k)
        require(name.split("/")[0] == p, "Project mismatch")
        rows[k] = dict(
            member=check_name(name),
            delta=payload,
            original=before,
            output=after,
            codec=codec,
            compressed=packed,
            size=size,
        )

    def load(file):
        return parse(tree.read(file))

    for path in sorted(tree.entries):
        if not (path.startswith("candidates/2026122") and path.endswith("/patches/manifest.json")):
            continue
        folder = path[: -len("patches/manifest.json")]
        index = load(folder + "index.json") if folder + "index.json" in tree.entries else None
        for key, row in load(path)["assets"].items():
            if index is not None:
                require(index[key]["final"] == row["final"] and index[key]["base"] == row["base"], key)
            expected = {n for n, h in row["final"].items() if row["original"].get(n) != h}
            require(
                set(row["patches"]) == expected
                and set(row.get("removed", [])) == row["original"].keys() - row["final"].keys(),
                key,
            )
            if visit:
                visit(folder, key, row["base"], row["final"])
            for n, r in row["patches"].items():
                add(
                    folder + "patches/" + key + "/" + n + ".zst",
                    key + "/" + n,
                    r["delta_sha256"],
                    row["original"].get(n),
                    row["final"][n],
                    "stream",
                    r["delta_bytes"],
                    r["bytes"],
                )
    if p == "Columbia":
        f = load(EARL + "index.json")["Columbia/EarlHall"]
        source = load(EARL + "basis.json")
        require(
            f["base"] == "NA_EarlHall_3x6" and source["base"] == "NA_EarlHall_3x5", "Unrecognized Earl option"
        )
        if visit:
            visit(EARL, "Columbia/EarlHall", f["base"], f["final"])
        for n, r in load(EARL + "patches.json").items():
            donor = n.replace("_3x6", "_3x5")
            add(
                EARL + "patches/" + n + ".zst",
                "Columbia/EarlHall/" + n,
                r["sha"],
                source["final"].get(donor),
                f["final"][n],
                "stream",
                r["bytes"],
            )
    if p == "Penn":
        for owner in ("HoustonHall", "IrvineAuditorium", "SteinbergDietrich"):
            root = PENN + owner + "/"
            f = load(root + "manifest.json")
            if visit:
                visit(root, "Penn/" + owner, None, f["candidate"])
            for n, h in f["deltas"].items():
                add(
                    root + n + ".zst",
                    "Penn/" + owner + "/" + n,
                    h,
                    f["source"][n],
                    f["candidate"][n],
                    "dictionary",
                )
    require(set(rows) == allparts, "Unaccounted secondary exports " + str(sorted(allparts - set(rows))[:3]))
    return rows


def study(blob, name):
    ext = PurePosixPath(name).suffix
    if ext == ".fbx":
        mesh = read_mesh(blob)
        record = measure(mesh, PurePosixPath(name).stem, deep=False)
        return {
            k: record[k]
            for k in (
                "version",
                "triangles",
                "vertices",
                "digest",
                "warnings",
                "degenerate",
                "duplicate",
                "opposing_pairs",
                "zero_uv",
                "uv_outside",
                "reversed_normals",
                "zero_normals",
                "flags",
            )
        }
    if ext == ".png":
        with Image.open(BytesIO(blob)) as img:
            require(
                img.format == "PNG" and 0 < img.width <= 8192 and 0 < img.height <= 8192, "Unsupported PNG"
            )
            img.verify()
            return dict(png=list(img.size), mode=img.mode)
    require(ext == ".json" and type(parse(blob)) is dict, "Unexpected member " + name)
    return dict(settings=True)


def replay(tree, records, fetch, initial):
    paths = {row["output"]: path for path, row in sorted(records.items())}
    visiting = set()

    @lru_cache(maxsize=2)
    def resolve(h):
        if h is None:
            return b""
        if h in initial or h not in paths:
            return fetch(h)
        require(h not in visiting and len(visiting) < 16, "Circular or excessive dependency")
        visiting.add(h)
        try:
            return rebuild(paths[h])
        finally:
            visiting.remove(h)

    def rebuild(path):
        row = records[path]
        data = tree.read(path)
        require(
            sha(data) == row["delta"] and (row["compressed"] is None or len(data) == row["compressed"]), path
        )
        raw = resolve(row["original"])
        require((sha(raw) if raw else None) == row["original"], "Predecessor " + path)
        if row["codec"] == "dictionary":
            result = unpack(data, raw)
        else:
            decoded = unpack(data)
            result = decode_alt(raw, decoded)
        require(
            sha(result) == row["output"] and (row["size"] is None or len(result) == row["size"]),
            "Output " + path,
        )
        return result

    return rebuild


def audit(repo, shared, source, dest):
    p = source.name
    with Tree(repo, TIPS[p]) as tree, Tree(shared, PORTABLE) as common:
        fetch, idx = portable(source, common)
        require(len(idx) == PACKS[p], p + " base register")
        initial = {h for r in idx.values() for h in r["final"].values()}
        records = plan(tree, p)
        rebuild = replay(tree, records, fetch, initial)
        reports = {}

        def profile(name, h, blob):
            require(sha(blob) == h, "Hash mismatch " + name)
            if h not in reports:
                reports[h] = study(blob, name)

        for i, (key, row) in enumerate(sorted(idx.items()), 1):
            for name, h in sorted(row["final"].items()):
                profile(key + "/" + name, h, fetch(h))
            if i % 10 == 0 or i == len(idx):
                print(p, "references", i, len(reports), flush=True)
        for i, path in enumerate(sorted(records), 1):
            r = records[path]
            profile(r["member"], r["output"], rebuild(path))
            if i % 25 == 0 or i == len(records):
                print(p, "replayed", i, len(reports), flush=True)
        summarize(p, tree, common, idx, source, records, reports, dest)


def summarize(p, tree, common, idx, source, records, reports, dest):
    expected = {h for r in idx.values() for h in r["final"].values()}
    expected.update(r["output"] for r in records.values())
    require(set(reports) == expected, "Incomplete alternate register")
    flags = Counter(f for r in reports.values() for f in r.get("flags", []))
    source_patches = [item for r in idx.values() for item in r["patch"].values()]
    totals = dict(
        standalone=len(idx),
        files=sum(len(r["final"]) for r in idx.values()),
        base_deltas=sum(not item.get("atlas") for item in source_patches),
        atlas_revisions=sum(bool(item.get("atlas")) for item in source_patches),
        patches=len(records),
        unique_outputs=len({r["output"] for r in records.values()}),
        distinct=len(reports),
        fbx=sum("triangles" in r for r in reports.values()),
        png=sum("png" in r for r in reports.values()),
        flags=dict(flags),
    )
    doc = dict(
        project=p,
        alternate=tree.revision,
        portable=common.revision,
        input_revision=parse((source / "inputs.json").read_bytes())["commit"],
        totals=totals,
        records=records,
        details=reports,
        editor="untested",
    )
    write_once(dest, (json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n").encode())
    print(p, totals, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("repo", "shared", "source", "dest"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    audit(**vars(args))
