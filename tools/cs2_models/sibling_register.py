"""Compare all pinned alternate building versions to the same body LOD limits."""

import argparse
from collections import Counter
import csv
from io import StringIO
import json
from pathlib import Path
import re

from pack import Tree, check_name, check_paths, parse, require, sha
from sibling_audit import TIPS, PACKS, PORTABLE, plan
from sibling_data import portable_index
from textures import write_once


HEADER = [
    "asset",
    "ready_name",
    "version",
    "path",
    "revision",
    "family_sha256",
    "body_near",
    "body_mid",
    "body_far",
    "total_near",
    "total_mid",
    "total_far",
    "body_limit_alerts",
    "fbx_alerts",
]


SELECTED = [
    "ready_near",
    "ready_mid",
    "ready_far",
    "ready_total_near",
    "ready_total_mid",
    "ready_total_far",
    "ready_bodies_sha256",
    "identical_body_tiers",
]
TIERS = ["near", "mid", "far"]
SUFFIX = ["", "_LOD1", "_LOD2"]


def selection(root, name, family, outputs):
    """Check all candidate mesh hashes and total each tier independently of the historical options."""
    from replay import file_bytes

    require(family["asset"] == name and family["kind"] == "building" and family["review"] == [], name)
    hashes = {}
    total = [0, 0, 0]
    for stem, item in family["meshes"].items():
        role = re.fullmatch(re.escape(name) + r"(?:_LOD([12]))?(?:_(?:Win|Gls|Gra|Wat|Wim))?", stem)
        require(role, "Unclassified candidate " + stem)
        path = family["directory"] + "/" + stem + ".fbx"
        h = sha(file_bytes(root, path))
        n = item["after"]["triangles"]
        require(h == item["output_sha256"] == outputs[path] and type(n) is int and n > 0, path)
        total[int(role[1] or 0)] += n
        hashes[stem] = h
    body = [family["meshes"][name + x]["after"]["triangles"] for x in SUFFIX]
    require(
        total == family["total"] and body == family["body"] and 2 * body[1] < body[0] and body[2] <= 500,
        "Check selected LOD totals " + name,
    )
    digest = [hashes[name + x] for x in SUFFIX]
    return [*body, *total, sha(json.dumps(digest, separators=(",", ":")).encode())], digest


def same_tiers(blob, base, hashes):
    return "|".join(
        label for label, x, h in zip(TIERS, SUFFIX, hashes, strict=True) if blob[base + x + ".fbx"] == h
    )


def version_row(key, ready, folder, commit, base, files, profiles):
    """Count actual FBX triangles. Window and glass submeshes affect totals only."""
    base = base or ready
    for value in (key, ready, folder, base):
        require(re.match(r"^[A-Za-z0-9]", check_name(value)), value)
    check_paths(files)
    require(
        all(h in profiles and re.fullmatch("[a-f0-9]{64}", h) for h in files.values()),
        key + " unverified member",
    )
    bodies = [base + suffix + ".fbx" for suffix in ("", "_LOD1", "_LOD2")]
    require(set(bodies) <= files.keys(), "Missing body " + key)
    numbers = {n: profiles[h]["triangles"] for n, h in files.items() if n.endswith(".fbx")}
    total = [0, 0, 0]
    flags = set()
    for name, triangles in numbers.items():
        match = re.fullmatch(re.escape(base) + r"(?:_LOD([12]))?(?:_(?:Win|Gls|Gra|Wat|Wim))?\.fbx", name)
        require(match and type(triangles) is int and triangles > 0, "Unexpected layer " + name)
        total[int(match[1] or 0)] += triangles
        flags.update(profiles[files[name]]["flags"])
    body = [numbers[n] for n in bodies]
    notices = []
    if 2 * body[1] >= body[0]:
        notices.append("mid")
    if body[2] > 500:
        notices.append("far")
    digest = sha(json.dumps(files, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode())
    return [
        key,
        ready,
        base,
        folder,
        commit,
        digest,
        *body,
        *total,
        "|".join(notices),
        "|".join(sorted(flags)),
    ]


def compare(repo, shared, study, p, work, output):
    from scope import validate_scope

    doc = parse(study.read_bytes())
    base = work / p
    build = parse((base / "build.json").read_bytes())
    validate_scope(base, build)
    outputs = parse((base / "output_sha256.json").read_bytes())
    require(build["project"] == p and build["revision"] == doc["input_revision"], "Different source revision")
    actual = {
        name: selection(work / "Ready" / p, name, family, outputs)
        for name, family in build["families"].items()
        if family["kind"] == "building"
    }
    with Tree(repo, TIPS[p]) as tree, Tree(shared, PORTABLE) as common:
        require(
            doc["project"] == p
            and doc["alternate"] == tree.revision
            and doc["portable"] == common.revision
            and doc["editor"] == "untested",
            "Different candidate set",
        )
        idx, _ = portable_index(common, p)
        require(
            len(idx) == len(actual) == PACKS[p] and {r["base"] for r in idx.values()} == actual.keys(),
            "Unmatched building families " + p,
        )
        versions = {}
        names = {}

        def visit(folder, key, base, files):
            path = folder.rstrip("/")
            identity = (key, path)
            require(key in idx and identity not in versions, "Repeated or foreign model " + key)
            for name, h in files.items():
                if name.endswith(".fbx"):
                    require(names.setdefault(h, name) == name, "One FBX appears with different names")
            name = idx[key]["base"]
            selected, hashes = actual[name]
            version = version_row(
                key,
                name,
                path,
                PORTABLE if path == "candidates/three-campus-portable" else tree.revision,
                base,
                files,
                doc["details"],
            )
            versions[identity] = version + selected + [same_tiers(files, version[2], hashes)]

        for key, r in idx.items():
            visit("candidates/three-campus-portable", key, r["base"], r["final"])
        records = plan(tree, p, visit)
        require(records == doc["records"], "Changed alternate descriptors")
        expected = {h for r in idx.values() for h in r["final"].values()} | {
            r["output"] for r in records.values()
        }
        require(
            doc["details"].keys() == expected
            and doc["totals"]["distinct"] == len(expected)
            and doc["totals"]["patches"] == len(records)
            and doc["totals"]["standalone"] == len(idx),
            "Incomplete comparison",
        )
        result = StringIO(newline="")
        writer = csv.writer(result, lineterminator="\n")
        writer.writerow(HEADER + SELECTED)
        writer.writerows(versions[k] for k in sorted(versions))
        write_once(output, result.getvalue().encode("utf-8"))
        print(
            p,
            len(versions),
            dict(Counter(row[HEADER.index("body_limit_alerts")] for row in versions.values())),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("p", choices=sorted(TIPS))
    for name in ("repo", "shared", "study", "work", "output"):
        cli.add_argument(name, type=Path)
    compare(**vars(cli.parse_args()))
