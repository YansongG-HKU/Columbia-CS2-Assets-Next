"""Replay reviewed panel partitions against exact post-registration body files."""

import json
from pathlib import Path
import numpy as np

from geometry import read_mesh
from pack import parse, require, sha
from surface_split import Body

FORMAT = "cs2-surface-plan-1"
LEVELS = ("", "_LOD1", "_LOD2")


def digest(rows):
    return sha(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode())


def extended(base, extension):
    """Pin the first surface pass so a later view study cannot silently replace it."""
    require(
        extension["format"] == "cs2-perspectives-1"
        and extension["baseline"] == digest(base)
        and extension["models"],
        "Wrong perspective input",
    )
    plans = dict(base)
    for stem, steps in extension["models"].items():
        require(isinstance(steps, list) and 1 <= len(steps) <= 8, "Invalid perspective passes")
        prior = base.get(stem)
        ready = prior["after"] if prior else steps[0]["before"]
        first = prior["before"] if prior else ready
        end = ready
        for step in steps:
            require(
                step["stem"] == stem
                and step["before"] == end
                and step["after"] != end
                and "precision" not in step
                and "hidden_fragments" not in step,
                "Unexpected perspective transition " + stem,
            )
            end = step["after"]
        plans[stem] = dict(stem=stem, before=first, after=end, primary=prior, precision=steps, baseline=ready)
    return plans


def sequential(raw, stem, plan):
    current = raw
    notes = []
    if plan["primary"]:
        current, _, stats = replace(current, stem, plan["primary"])
        notes.append(stats)
    require(sha(current) == plan["baseline"], "Wrong first pass")
    for stage in plan["precision"]:
        current, profile, stats = replace(current, stem, stage)
        notes.append(stats)
    require(sha(current) == plan["after"] and plan["before"] != plan["after"], "Invalid final pass")
    totals = {
        k: sum(v[k] for v in notes)
        for k in ("modified", "inserted", "removed_overlap_m2", "symmetric_error_m2", "hidden_removed")
    }
    totals.update(
        largest_separation_m=max(v["largest_separation_m"] for v in notes),
        intermediate_sha256=sha(raw),
        plan_sha256=digest(plan),
        steps=notes,
        baseline=plan["baseline"],
    )
    require(totals["symmetric_error_m2"] < 1.0e-4, "Combined coverage tolerance exceeded")
    return current, profile, totals


def manifest(project, revision):
    require(project in {"Next", "Columbia", "Penn", "Chicago", "Skybridge"}, "Unknown project")
    source = Path(__file__).with_name("finishes") / (project + ".json")
    doc = parse(source.read_bytes())
    require(
        doc["format"] == FORMAT and doc["revision"] == revision and doc["project"] == project,
        "Wrong finish plan version",
    )
    require(
        doc["models"] and all(name == row["stem"] for name, row in doc["models"].items()),
        "Empty or inconsistent finish list",
    )
    extra = source.with_name(project + "-perspectives.json")
    if extra.exists():
        layers = parse(extra.read_bytes())
        require(layers["project"] == project and layers["revision"] == revision, "Wrong project extension")
        return extended(doc["models"], layers)
    return doc["models"]


def replace(raw, stem, plan):
    require(sha(raw) == plan["before"] and stem == plan["stem"], "Unexpected body source " + stem)
    if "precision" in plan:
        return sequential(raw, stem, plan)
    mesh = read_mesh(raw)
    worker = Body(raw, mesh)
    extra = {}
    if "edge_strip" in plan:
        from panel_edge import trim

        require(
            plan["edge_strip"] is True
            and stem.endswith("_LOD2")
            and not plan["hidden"]
            and len(plan["cuts"]) == 1,
            "Invalid end strip",
        )
        op, extra = trim(worker, *plan["cuts"][0])
        changes = [op]
        hidden = []
    elif "roof" in plan:
        from roof_joints import low_library, LOW

        require(plan["roof"] == "low_library" and stem == LOW, "Unknown roof joint")
        changes, extra = low_library(worker)
        hidden = []
    elif "tread" in plan:
        from roof_joints import lewisohn, LEWISOHN

        require(plan["tread"] == "lewisohn" and stem == LEWISOHN, "Unknown landing joint")
        changes, extra = lewisohn(worker)
        hidden = []
    else:
        worker.stabilize = plan.get("stabilize_uv", False)
        worker.trim_fragments = plan.get("trim_fragments", False)
        worker.quantized = plan.get("quantized_affine", False)
        require(not worker.quantized or stem.endswith("_LOD2"), "Unexpected far chart option")
        changes = []
        for parents, above in plan["cuts"]:
            require(
                parents
                and above
                and min(parents + above) >= 0
                and max(parents + above) < len(mesh.sizes)
                and len(set(parents)) == len(parents),
                "Invalid clipping set",
            )
            changes.append(worker.cut(parents, above))
        hidden = plan["hidden"]
        require(
            not hidden
            or (stem.endswith(("_LOD1", "_LOD2")) and min(hidden) >= 0 and max(hidden) < len(mesh.sizes)),
            "Invalid LOD reserve",
        )
        if hidden:
            require(
                not np.intersect1d(np.concatenate([q.above for q in changes]), hidden).size,
                "Removed a covering face",
            )
    out, after, profile, stats = worker.write(raw, stem, changes, hidden)
    if "hidden_fragments" in plan:
        from surface_reserve import finish_lod

        require(sha(out) == plan["partition_sha256"], "Unexpected intermediate triangulation")
        out, after, profile, stats = finish_lod(out, after, stem, stats, plan["hidden_fragments"])
    require(sha(out) == plan["after"], "Finish recipe drift " + stem)
    require(
        np.allclose(mesh.info["world_linear"], after.info["world_linear"], rtol=0, atol=1.0e-12),
        "Object basis changed " + stem,
    )
    return out, profile, dict(**stats, **extra, intermediate_sha256=sha(raw), plan_sha256=digest(plan))


def apply(streams, records, asset, plans):
    for level in LEVELS:
        stem = asset + level
        if stem not in plans:
            continue
        plan = plans[stem]
        record = records[stem]
        require(record["output_sha256"] == plan["before"], "Stale predecessor " + stem)
        blob, profile, note = replace(streams[stem], stem, plan)
        streams[stem] = blob
        record["details"]["surface_finish"] = note
        first = plan.get("primary", plan)
        if first:
            record["changes"].append(
                "retile_far_roof"
                if "roof" in first
                else "landing_joint"
                if "tread" in first
                else "partition_body_finishes"
            )
        if "precision" in plan:
            record["changes"].append("extended_views")
            if any(stage.get("edge_strip") for stage in plan["precision"]):
                record["changes"].append("trim_end_strip")
        record.update(output_sha256=sha(blob), after=profile)


def validate(build):
    plans = manifest(build["project"], build["revision"])
    require(build.get("body_plan") == digest(plans), "Unreviewed body choices")
    observed = set()
    for item in build["families"].values():
        for stem, rec in item["meshes"].items():
            note = rec["details"].get("surface_finish")
            if note is None:
                continue
            require(
                stem in plans
                and stem not in observed
                and rec["output_sha256"] == plans[stem]["after"]
                and note["plan_sha256"] == digest(plans[stem])
                and note["intermediate_sha256"] == plans[stem]["before"],
                "Unexpected surface edit " + stem,
            )
            observed.add(stem)
    require(observed == set(plans), "Missing body choices")
