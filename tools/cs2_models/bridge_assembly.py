"""Verify bridge and attachment positioning in the Blender source convention."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from assemblies import render
from pack import parse, require, sha
from scope import validate_scope


def nearest(mesh, bed):
    """Minimum sampled prop vertex to body triangle distance, in metres.

    The witness is useful for comparing levels. It is an upper bound on the
    exact surface separation, not a collision or walkability certificate.
    """
    from trimesh.triangles import closest_point

    pos = bed.position
    tri = mesh.position[mesh.indices.reshape(-1, 3)]
    reach = 0.6
    near = ((tri.min(1) < pos.max(0) + reach) & (tri.max(1) > pos.min(0) - reach)).all(1)
    if not near.any():
        return None
    tri = tri[near]
    minimum = np.inf
    for start in range(0, len(pos), 32):
        points = pos[start : start + 32]
        query = np.repeat(points, len(tri), axis=0)
        closest = closest_point(np.tile(tri, (len(points), 1, 1)), query)
        minimum = min(minimum, np.linalg.norm(closest - query, axis=1).min())
    return round(float(minimum), 6)


def probe_attachments(group, tier, bodies):
    body = bodies[group["instances"][0]["asset"]]
    for row in group["instances"][1:]:
        target = bodies[row["id"]]
        row.setdefault("sample_gap_m", {})[tier] = nearest(body, target)


def place(bridge, level):
    instances = [dict(asset=bridge, quarter_turns=0, offset_m=[0.0, 0.0, 0.0])]
    for prop in level["props"]:
        name = prop["asset"]
        for j, v in enumerate(prop["placements"]):
            x, y, z = v["origin_world_m"]
            rx, ry, rz = v["rotation_degrees"]
            require(rx == ry == 0 and rz in (0, 90), "New bridge rotation convention")
            instances.append(
                dict(
                    asset=name,
                    id=name + "#" + str(j + 1),
                    quarter_turns=rz // 90,
                    offset_m=[x, z, -y],
                    source_xyz=[x, y, z],
                    source_rotation=[rx, ry, rz],
                )
            )
    require(len({r["id"] for r in instances[1:]}) == len(instances) - 1, "Duplicate placement ID")
    return dict(instances=instances)


def run(evidence, root, output):
    build = parse((evidence / "build.json").read_bytes())
    validate_scope(evidence, build)
    audit = parse((evidence / "assembly-audit.json").read_bytes())
    data = (evidence / "assembly-placement.json").read_bytes()
    require(
        build["project"] == "Skybridge" and sha(data) == audit["placement_sha256"], "Placement ledger drift"
    )
    groups = {}
    table = [
        [
            "bridge",
            "attachment",
            "source_x",
            "source_y",
            "source_z",
            "rotation_z_degrees",
            "y_up_x",
            "y_up_y",
            "y_up_z",
            "main_sample_gap_m",
            "lod1_sample_gap_m",
            "lod2_sample_gap_m",
        ]
    ]
    output.mkdir(exist_ok=True, parents=True)
    for key, levels in parse(data).items():
        group = place(key, levels["Main"])
        for tier, level in levels.items():
            trial = place(key, level)
            for row, actual in zip(group["instances"][1:], trial["instances"][1:], strict=True):
                require(
                    actual["id"] == row["id"] and actual["quarter_turns"] == row["quarter_turns"],
                    "Unexpected attachment order or angle",
                )
                row.setdefault("level_offsets", {})[tier] = actual["offset_m"]
        groups[key] = group
        render(group, key, output, build["families"], root)
        for row in group["instances"][1:]:
            measurements = row["sample_gap_m"]
            require(
                all(v is not None and v < 0.03 for v in measurements.values()),
                "Review attachment " + key + row["id"],
            )
            table.append(
                [
                    key,
                    row["id"],
                    *row["source_xyz"],
                    row["source_rotation"][2],
                    *row["offset_m"],
                    measurements["Main"],
                    measurements["LOD1"],
                    measurements["LOD2"],
                ]
            )
        print(
            key,
            len(group["instances"]) - 1,
            [r["min_iou"] for r in group["silhouettes"].values()],
            flush=True,
        )
    require(
        len(table) == 89 and len(groups) == 11 and all(len(g["images"]) == 6 for g in groups.values()),
        "Wrong bridge or placement count",
    )
    report = dict(
        revision=build["revision"],
        placement_sha256=sha(data),
        groups=groups,
        build_sha256=sha((evidence / "build.json").read_bytes()),
    )
    (evidence / "assemblies.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf8"
    )
    with (evidence / "attachments.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows(table)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("evidence", "root", "output"):
        p.add_argument(arg, type=Path)
    run(**vars(p.parse_args()))
