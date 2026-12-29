"""Publish checked, position-specific Chicago overlays alongside the standalone patch."""

from io import BytesIO
import json
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from pack import parse, sha, require
from delivery import portable
from assembly_option import ZIP, changes, collect, read_changes, LAYERS


def reviewed(folder):
    source = folder / "assembly-joins.json"
    book = parse(source.read_bytes())
    require(
        book["assembly_sha256"] == sha((folder / "assemblies.json").read_bytes())
        and book["project"] == folder.name
        and book["editor"] == "untested",
        "Stale group report",
    )
    proof = {}
    points = {}
    if folder.name == "Chicago":
        from assembly_finish import PLAN

        require(sha(PLAN.read_bytes()) == book["plan_sha256"], "Stale group plan")
        read = parse((folder / "joint-readback.json").read_bytes())
        require(
            read["study"] == sha(source.read_bytes()) and read["revision"] == book["revision"],
            "Stale Blender test",
        )
        proof = read["files"]
        witnessed = parse((folder / "joint-points.json").read_bytes())
        require(
            all(witnessed[k] == book[k] for k in ("assembly_sha256", "plan_sha256")), "Stale joint points"
        )
        points = witnessed["points"]
        book["blender"] = read["blender"]
    paths = set()
    for key, g in book["groups"].items():
        require(set(g["layers"]) == set(LAYERS), "Placement tier missing")
        for level, tier in g["layers"].items():
            edits = tier["edits"]
            require(
                bool(edits) == bool(tier["before"]["conflict"])
                and not tier.get("after", tier["before"])["conflict"],
                "Stale contact checks",
            )
            require(
                tier["before"].get("local_conflict", 0) == 0
                and tier.get("after", {}).get("local_conflict", 0) == 0,
                "Unresolved internal conflict",
            )
            if edits:
                samples = points.pop(key + ("" if level == "Main" else level))
                wanted = {
                    k
                    for k, row in tier["before"]["pairs"].items()
                    if not row["internal"] and row["conflict_pairs"]
                }
                require(
                    wanted == {"+".join(p["models"]) for p in samples}
                    and len(samples) == len(wanted)
                    and all(p["flags"] & 6 for p in samples),
                    "Missing joint point",
                )
                tier["samples"] = samples
                studies = tier["comparison"]
                require(
                    sum(s["cameras"] for s in studies) == 225
                    and all(not (s["lost"] or s["added"] or s["pixels_over_threshold"]) for s in studies),
                    "Incomplete profile test",
                )
                require(
                    tier["after"].get("local_conflict", 0) <= tier["before"].get("local_conflict", 0),
                    "New local conflicts",
                )
            for r in edits.values():
                path = key + "/" + r["path"]
                require(path not in paths, "Duplicate optional body")
                paths.add(path)
                check = proof[path]
                require(
                    check["sha256"] == r["after"] == sha(portable(folder / "joint-options" / path))
                    and check["triangles"] == r["triangles"]
                    and check["vertices"] == r["vertices"]
                    and check["changed_normals_1deg"] == 0
                    and check["corner_uv_error"] < 1.0e-6
                    and check["max_world_error_m"] < 0.0002,
                    "Assembly readback changed",
                )
                r["readback"] = check
    require(not points and paths == set(proof), "Unexpected overlay proof")
    return book


def summary(book):
    rows = [
        [
            "group",
            "level",
            "original_conflict_pixels",
            "final_conflict_pixels",
            "revised_bodies",
            "triangles_before",
            "triangles_after",
            "removed_area_m2",
            "profile_views",
            "max_depth_delta_m",
            "member_conflict_pixels_after",
            "window_rays",
            "placement_only",
        ]
    ]
    count = 0
    for key, g in book["groups"].items():
        count += int(any(t["edits"] for t in g["layers"].values()))
        for level in LAYERS:
            tier = g["layers"][level]
            edits = tier["edits"]
            values = list(edits.values())
            profiles = tier.get("comparison", [])
            rows.append(
                [
                    key,
                    level,
                    tier["before"]["conflict"],
                    tier.get("after", tier["before"])["conflict"],
                    " / ".join(sorted(edits)),
                    sum(v["original"] for v in values),
                    sum(v["triangles"] for v in values),
                    sum(v["stats"]["removed_overlap_m2"] for v in values),
                    sum(s["cameras"] for s in profiles),
                    max((s["max_depth_delta_m"] for s in profiles), default=""),
                    tier.get("after", {}).get("local_conflict", ""),
                    sum(v["windows"].get("after", {}).get("probes", 0) for v in values),
                    bool(values),
                ]
            )
    return rows, dict(
        groups=len(book["groups"]),
        tiers=len(rows) - 1,
        changed_groups=count,
        changed_tiers=sum(bool(r[4]) for r in rows[1:]),
        conflict_before=sum(r[2] for r in rows[1:]),
        conflict_after=sum(r[3] for r in rows[1:]),
        profile_views=sum(r[8] for r in rows[1:]),
        samples=sum(len(t.get("samples", [])) for g in book["groups"].values() for t in g["layers"].values()),
        window_probes=sum(r[11] for r in rows[1:]),
        local_samples_retained=sum(r[10] or 0 for r in rows[1:]),
    )


def publish(root, doc, ready, quality, csv_file):
    from surface_edits import digest
    from assembly_option import selection
    from textures import write_once

    book = reviewed(root)
    require(book["project"] == "Chicago" and book["revision"] == doc["revision"], "Wrong project")
    for key, g in book["groups"].items():
        g["required"] = sorted(collect(g["placement"], doc, ready))
    expected = changes(book, doc)
    output = BytesIO()
    with ZipFile(output, "w") as z:
        for path in sorted(expected):
            meta = ZipInfo(path, (2026, 12, 26, 0, 0, 0))
            meta.create_system = 3
            meta.external_attr = 0o100644 << 16
            z.writestr(
                meta, portable(root / "joint-options" / path), compress_type=ZIP_DEFLATED, compresslevel=6
            )
    data = output.getvalue()
    read_changes(data, expected)
    rows, stats = summary(book)
    csv_file(quality / "assembly-joins.csv", rows)
    poses = [
        [
            "group",
            "asset",
            "member_folder",
            "yaw_degrees_about_Y",
            "shift_x_m",
            "shift_y_m",
            "shift_z_m",
            "changed_bodies",
            "scene_sha256",
        ]
    ]
    for key, item in book["groups"].items():
        for k, rec in item["placement"].items():
            poses.append(
                [
                    key,
                    k,
                    rec["directory"],
                    rec["yaw"] * 90,
                    *rec["shift"],
                    " / ".join(level for level, t in item["layers"].items() if k in t["edits"]),
                    item["scene"],
                ]
            )
    csv_file(quality / "assembly-poses.csv", poses)
    stats["poses_sha256"] = sha((quality / "assembly-poses.csv").read_bytes())
    stats["ready_files"] = len(selection(doc, book))
    raw = (json.dumps(book, sort_keys=True, indent=2) + "\n").encode()
    write_once(quality / ZIP, data)
    write_once(quality / "assembly-joins.json", raw)
    stats.update(
        bodies=len(expected),
        plan=book["plan_sha256"],
        report_sha256=sha(raw),
        overlay_sha256=sha(data),
        csv_sha256=sha((quality / "assembly-joins.csv").read_bytes()),
        fbx_sha256=digest({k: v["after"] for k, v in expected.items()}),
    )
    return stats
