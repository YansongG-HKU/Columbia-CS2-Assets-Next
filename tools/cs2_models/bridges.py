"""Verify placement, triangle costs and geometry of the eleven static assemblies."""

import argparse
import csv
import io
import json
from pathlib import Path, PurePosixPath as P

import numpy as np
from geometry import read_mesh, overlap_faces
from sheet_uv import profile
from pack import Tree, parse, require, sha
from bridge_lod import recipes, check_materials, rebuild
from textures import ROLES
from repair import convert

BASE = "model-qa/20261224-0500/"
TIERS = ("Main", "_LOD1", "_LOD2")
COUNT_NAMES = (
    "body_triangles",
    "glazing_triangles",
    "prop_count_instances",
    "instance_triangles",
    "assembly_triangles",
)


def validate(repo, root, output):
    build = parse((root / "build.json").read_bytes())
    require(build["project"] == "Skybridge" and not build["pending"], "Incomplete bridge project")
    with Tree(repo, build["revision"]) as tree:
        placement = tree.read(BASE + "assembly-placement.json")
        ledger = tree.read(BASE + "LOD-ledger.tsv")
    assembly = parse(placement)
    rows = list(csv.DictReader(io.StringIO(ledger.decode("utf-8-sig")), delimiter="\t"))
    costs = {(r["family"], r["tier"]): r for r in rows}
    require(
        len(assembly) == 11 and len(rows) == len(costs) == 33, "Expected 33 distinct bill-of-materials rows"
    )
    records = {}
    updated = {}
    selected = recipes()
    from surface_edits import manifest, apply, validate as validate_plan
    from object_basis import family as register

    plans = {}
    if build.get("body_plan"):
        validate_plan(build)
        plans = manifest("Skybridge", build["revision"])
    original = {}
    for asset, family in build["families"].items():

        def source(stem):
            return (root / "reference" / family["directory"] / (stem + ".fbx")).read_bytes()

        streams = {}
        details = {}
        # Replay from the archived main mesh, including selection *before*
        # registration and finish trimming. Never use a trimmed mesh as an
        # input to a source-indexed recipe.
        for stem in sorted(family["meshes"]):
            path = family["directory"] + "/" + stem + ".fbx"
            raw, fresh = convert(source(stem), stem)
            original[path] = fresh["before"]["triangles"]
            if asset in selected and stem in (asset + "_LOD1", asset + "_LOD2"):
                maps = {
                    role: output / family["textures"][stem + "_" + role + ".png"]["path"] for role in ROLES
                }
                raw, fresh = rebuild(asset, stem, streams[asset], details[asset], raw, fresh, maps)
            streams[stem] = raw
            details[stem] = fresh
        register(streams, details, asset)
        apply(streams, details, asset, plans)
        if asset in selected:
            updated[asset] = check_materials(read_mesh(streams[asset]), asset, family, output)
            for level in ("LOD1", "LOD2"):
                updated[asset][level] = details[asset + "_" + level]["details"]["bridge_rebuild"][
                    "projection"
                ]
        for stem, mesh in family["meshes"].items():
            path = family["directory"] + "/" + stem + ".fbx"
            current_bytes = (output / path).read_bytes()
            require(
                path not in records
                and sha(current_bytes) == mesh["output_sha256"]
                and current_bytes == streams[stem]
                and details[stem] == mesh,
                "Bridge replay " + path,
            )
            if stem.endswith("_Gls") and mesh["before"]["digest"] != mesh["after"]["digest"]:
                require("metric_shader_uv" in mesh["changes"], path)
                old = read_mesh(source(stem))
                current = read_mesh(current_bytes)
                require(
                    all(
                        np.array_equal(getattr(old, k), getattr(current, k))
                        for k in ("position", "indices", "sizes", "normal")
                    ),
                    path,
                )
                uv = current.uv.astype(np.float32).astype(np.float64).reshape(-1, 3, 2)
                xyz = current.position[current.indices.reshape(-1, 3)]
                stretch = profile(xyz, uv)["max_stretch"]
                require(stretch is not None and stretch <= 1.01 and not overlap_faces(uv), path)
            records[path] = mesh["after"]
    require(
        updated.keys() == selected.keys() and all({"LOD1", "LOD2"} <= v.keys() for v in updated.values()),
        "Unaccounted LOD replacements",
    )
    used = set()

    def count(n):
        used.add(n)
        return records[n]["triangles"]

    historical = [sum(int(r["assembly_triangles"]) for r in rows if r["tier"] == t) for t in TIERS]
    total = 0
    drift = 0.0
    for key, levels in assembly.items():
        require(set(levels) == set(TIERS), key)
        initial = {}
        for tier in TIERS:
            row = costs[key, tier]
            suffix = "" if tier == "Main" else tier
            level = levels[tier]
            body = level["body"]
            require(P(body).stem == key + suffix and body == row["body_file"], body)
            triangles = count(body)
            old = original[body]
            require(old == level["triangles"] and (old == triangles or key + suffix in plans), body)
            glass = 0
            for g in level["glazing"]:
                require(P(g["file"]).stem == key + suffix + "_Gls" and count(g["file"]) == g["triangles"], g)
                glass += g["triangles"]
            instances = expense = 0
            poses = {}
            for prop in level["props"]:
                name = prop["asset"]
                require(
                    P(prop["mesh"]).stem == name + suffix and count(prop["mesh"]) == prop["triangles_each"],
                    name,
                )
                for i, p in enumerate(prop["placements"]):
                    vector = np.array(p["origin_world_m"] + p["rotation_degrees"], float)
                    require(vector.shape == (6,) and np.isfinite(vector).all(), name)
                    require((name, i) not in poses, "Duplicate placement record")
                    poses[name, i] = vector
                instances += len(prop["placements"])
                expense += prop["triangles_each"] * len(prop["placements"])
            recorded = old + glass + expense
            complete = triangles + glass + expense
            require(recorded == level["assembly_triangles"], key)
            require(
                [int(row[n]) for n in COUNT_NAMES] == [old, glass, instances, expense, recorded], key + tier
            )
            level.update(triangles=triangles, assembly_triangles=complete)
            row.update(body_triangles=str(triangles), assembly_triangles=str(complete))
            if not suffix:
                initial = poses
                total += instances
            else:
                require(poses.keys() == initial.keys(), "Prop list drift " + key)
                for n, v in initial.items():
                    require(np.array_equal(poses[n][3:], v[3:]), "Prop rotation drift")
                    drift = max(drift, float(np.abs(poses[n][:3] - v[:3]).max()))
    require(drift < 1e-5 and used == records.keys(), "Drifting or orphaned bridge part")
    require(total == 88 and len(used) == 84, "Unexpected placement count")
    # Preserve placement vectors and comments exactly. Only the two cost
    # columns are recomputed. Retain hashes of both archived documents.
    baseline = dict(
        placement_sha256=sha(placement), ledger_sha256=sha(ledger), triangles_including_instances=historical
    )
    if plans:
        placement = (json.dumps(assembly, ensure_ascii=False, indent=2) + "\n").encode()
        current = io.StringIO()
        writer = csv.DictWriter(current, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        ledger = current.getvalue().encode()
    for name, data in (("assembly-placement.json", placement), ("LOD-ledger.tsv", ledger)):
        (root / name).write_bytes(data)
    report = {
        "source": baseline,
        "index_rows": len(rows),
        "body_families": len(assembly),
        "unique_fbx": len(records),
        "main_prop_instances": total,
        "max_pose_drift_m": drift,
        "triangles_including_instances": [
            sum(int(r["assembly_triangles"]) for r in rows if r["tier"] == t) for t in TIERS
        ],
        "placement_sha256": sha(placement),
        "ledger_sha256": sha(ledger),
        "replacements": updated,
    }
    (root / "assembly-audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print({k: v for k, v in report.items() if k != "replacements"})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("repo", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    validate(**vars(cli.parse_args()))
