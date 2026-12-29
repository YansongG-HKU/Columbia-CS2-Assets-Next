"""Recheck standalone panels and each placed member at the scale of its assembly."""

import argparse
from collections import Counter
from dataclasses import replace as position
import json
from pathlib import Path

from assemblies import assemble, turn, offset
from assembly_contacts import inspect, views
from assembly_finish import maps_for
from depth_check import oriented, probes
from geometry import read_mesh
from pack import check_name, parse, sha, require
from retopology import backing
from scope import validate_scope
from surface_edits import LEVELS, manifest, replace, validate
from surface_plan import image_of
from surface_review import profile
from textures import write_once


HEAD = [
    "project",
    "body",
    "first_pass_body_sha256",
    "output_body_sha256",
    "supplementary_views",
    "pixels_before",
    "pixels_after",
    "assembly_instances",
    "assembly_views_per_instance",
    "member_pixels_before",
    "member_pixels_after",
    "comparison_views",
    "max_depth_delta_m",
    "support_probes",
]


def checked(path, expected):
    blob = path.read_bytes()
    require(sha(blob) == expected, "Unexpected data in " + path.name)
    return blob


def first_body(root, row, stem, plan):
    """Rebuild the precise endpoint against which the camera extension was designed."""
    raw = checked(root / check_name(row["directory"]) / (stem + ".fbx"), plan["before"])
    if plan["primary"]:
        raw = replace(raw, stem, plan["primary"])[0]
    require(sha(raw) == plan["baseline"], "Previous finish drift")
    return raw


def reviewed_frames(mesh, rgb, bridge):
    pairs = oriented(mesh)
    frames = []
    if len(pairs):
        for res, angles in views(bridge)[-2:]:
            _, summary = probes(mesh, rgb, pairs, res, angles)
            frames.append(dict(resolution=res, cameras=len(angles), **summary))
    return dict(contacts=len(pairs), frames=frames)


def standalone(row, stem, ready, source, plan):
    folder = ready / check_name(row["directory"])
    head = row["meshes"][stem]
    binary = checked(folder / (stem + ".fbx"), head["output_sha256"])
    texture = row["textures"][stem + "_BaseColor.png"]
    path = ready / check_name(texture["path"])
    checked(path, texture["output_sha256"])
    bridge = row["kind"] == "bridge"
    final = read_mesh(binary)
    candidate, palette = image_of(final, path, texture)
    end = reviewed_frames(candidate, palette, bridge)
    result = dict(baseline=sha(binary), verified=sha(binary), before=end, after=end)
    if "precision" in plan:
        raw = first_body(source, row, stem, plan)
        initial = read_mesh(raw)
        shown, _ = image_of(initial, path, texture)
        start = reviewed_frames(shown, palette, bridge)
        comparisons = [profile(shown, candidate, angles, res) for res, angles in views(bridge)]
        windows = []
        win = stem + "_Win"
        if win in row["meshes"]:
            data = checked(folder / (win + ".fbx"), row["meshes"][win]["output_sha256"])
            windows.append(read_mesh(data))
        result.update(
            baseline=sha(raw), before=start, comparison=comparisons, support=backing(initial, final, windows)
        )
    return result


def placements(group):
    if "instances" in group:
        return [(row.get("id", row["asset"]), row["asset"], row) for row in group["instances"]]
    return [(name, name, row) for name, row in group["members"].items()]


def within(bodies, maps, bridge):
    _, pixels = inspect(bodies, maps, bridge, bodies, local_only=True)
    return dict(Counter(key for key, *_ in pixels))


def layer(group, level, db, ready, source, plans, bridge):
    items, colors, bodies = assemble(group, db, ready, level)
    maps = maps_for(colors, bodies)
    del items, colors
    initial = bodies.copy()
    ids = {}
    changed = False
    for key, name, pose in placements(group):
        stem = name + level
        ids[key] = stem
        plan = plans.get(stem, {})
        if "precision" not in plan:
            continue
        changed = True
        info = db[name]
        raw = first_body(source, info, stem, plan)
        tex = info["textures"][stem + "_BaseColor.png"]
        face, _ = image_of(read_mesh(raw), ready / check_name(tex["path"]), tex)
        matrix = turn(pose["quarter_turns"])
        initial[key] = position(
            face, position=face.position @ matrix + offset(pose, level), normal=face.normal @ matrix
        )
    require(
        len(ids) == len(bodies) == len(placements(group)) and set(bodies) == set(ids),
        "Mismatched group members",
    )
    before = within(initial, maps, bridge)
    after = within(bodies, maps, bridge) if changed else before
    return dict(members=ids, before=before, after=after)


def expected(bridge):
    grids = views(bridge)
    return [(r, len(a)) for r, a in grids]


def counts(measure, grid):
    records = measure["frames"]
    n = measure["contacts"]
    require(
        type(n) is int
        and n >= 0
        and [(r["resolution"], r["cameras"]) for r in records] == (grid[-2:] if n else [])
        and all(
            r["coplanar_pairs"] == n and 0 <= r["conflict_pixels"] <= r["occupied_pixels"] for r in records
        ),
        "Missing supplementary cameras",
    )
    return sum(r["conflict_pixels"] for r in records)


def verify_measurement(stem, info, plan, rec, grid, group_counts, assembly_grid):
    final = info["meshes"][stem]["output_sha256"]
    edited = "precision" in plan
    require(
        rec["verified"] == final
        and rec["baseline"] == (plan["baseline"] if edited else final)
        and (rec["baseline"] != final) == edited,
        stem + " perspective binding",
    )
    start, end = (counts(rec[x], grid) for x in ("before", "after"))
    members, before, after = group_counts
    require(
        end == after == 0 and edited == bool(start + before),
        stem + " unresolved or unjustified perspective repair",
    )
    count = delta = rays = None
    if edited:
        comp = rec["comparison"]
        require(
            [(r["resolution"], r["cameras"]) for r in comp] == grid
            and all(
                r["lost"] == r["added"] == r["pixels_over_threshold"] == 0
                and r["min_iou"] == 1
                and r["depth_threshold_m"] == 0.001
                and 0 <= r["max_depth_delta_m"] <= 0.001
                and r["reference_pixels"] > 0
                for r in comp
            ),
            stem + " perspective depth change",
        )
        count = sum(r["cameras"] for r in comp)
        delta = max(r["max_depth_delta_m"] for r in comp)
        from finish_audit import check_support

        rays = check_support(stem, info, rec["support"])
    else:
        require(rec["before"] == rec["after"] and "comparison" not in rec, "Unexpected extension")
    return [
        stem,
        rec["baseline"],
        rec["verified"],
        sum(n for _, n in grid[-2:]),
        start,
        end,
        members,
        sum(n for _, n in assembly_grid) if members else 0,
        before,
        after,
        count,
        delta,
        rays,
    ]


def verify_group_entries(build, book, placements_doc=None):
    project = build["project"]
    expected_groups = {"Chicago": 18, "Skybridge": 11}.get(project, 0)
    study = book["groups"]
    require(len(study) == expected_groups, "Missing perspective groups")
    if expected_groups:
        require(
            isinstance(book.get("assembly_sha256"), str) and len(book["assembly_sha256"]) == 64,
            "Unbound placement",
        )
    if placements_doc is not None:
        require(sha(placements_doc) == book["assembly_sha256"], "Placement study changed")
        doc = parse(placements_doc)
        require(set(study) == set(doc["groups"]), "Wrong groups")
    hitmap = {}
    for key, tiers in study.items():
        require(set(tiers) == {level or "Main" for level in LEVELS}, "Incomplete tier coverage")
        for label, test in tiers.items():
            level = "" if label == "Main" else label
            ids = test["members"]
            require(
                ids and set(test["before"]) <= set(ids) and not test["after"],
                key + level + " unresolved member pixels",
            )
            if placements_doc is not None:
                required = {i: name + level for i, name, _ in placements(doc["groups"][key])}
                require(ids == required, "Wrong member list")
            for instance, stem in ids.items():
                value = test["before"].get(instance, 0)
                require(
                    type(value) is int and value >= 0 and stem in book["bodies"],
                    "Unexpected assembly evidence",
                )
                record = hitmap.setdefault(stem, [0, 0, 0])
                record[0] += 1
                record[1] += value
    return hitmap


def perspective_rows(build, book, placements_doc=None):
    project = build["project"]
    require(
        book["project"] == project
        and book["revision"] == build["revision"]
        and book["plan"] == build["body_plan"],
        "Stale perspective study",
    )
    plans = manifest(project, build["revision"])
    totals = verify_group_entries(build, book, placements_doc)
    # Props on bridges have their own standalone grid. An attached instance
    # is evaluated in the bridge frame, which also includes underside views.
    assembly_grid = expected(project == "Skybridge")
    rows = [HEAD]
    for asset, info in build["families"].items():
        grid = expected(info["kind"] == "bridge")
        for level in LEVELS:
            stem = asset + level
            rec = book["bodies"][stem]
            fields = verify_measurement(
                stem, info, plans.get(stem, {}), rec, grid, totals.get(stem, (0, 0, 0)), assembly_grid
            )
            rows.append([project, *fields])
    require(len(rows) - 1 == len(book["bodies"]), "Unexpected perspective records")
    return rows


def audit(home, project, source, dest):
    folder = home / project
    ready = home / "Ready" / project
    build_path = folder / "build.json"
    build = parse(build_path.read_bytes())
    require(project == build["project"], "Wrong project")
    validate_scope(folder, build)
    validate(build)
    require(
        not dest.exists()
        and not dest.is_symlink()
        and all(not dest.resolve().is_relative_to(f.resolve()) for f in (folder, ready, source)),
        "Choose a fresh output path",
    )
    db = build["families"]
    plans = manifest(project, build["revision"])
    book = dict(project=project, revision=build["revision"], plan=build["body_plan"], bodies={}, groups={})
    raw = None
    if project in ("Chicago", "Skybridge"):
        raw = (folder / "assemblies.json").read_bytes()
        doc = parse(raw)
        require(doc["build_sha256"] == sha(build_path.read_bytes()), "Assembly drift")
        book["assembly_sha256"] = sha(raw)
        for key, group in doc["groups"].items():
            tests = book["groups"][key] = {}
            for level in LEVELS:
                row = layer(group, level, db, ready, source, plans, project == "Skybridge")
                tests[level or "Main"] = row
                print(project, key, level or "Main", row["before"], row["after"], flush=True)
                require(not row["after"], "Local conflict in " + key + level)
    for asset, info in db.items():
        for level in LEVELS:
            stem = asset + level
            rec = standalone(info, stem, ready, source, plans.get(stem, {}))
            book["bodies"][stem] = rec
            print(
                project,
                stem,
                len(book["bodies"]),
                *(sum(r["conflict_pixels"] for r in rec[x]["frames"]) for x in ("before", "after")),
                flush=True,
            )
    data = perspective_rows(build, book, raw)[1:]
    write_once(dest, (json.dumps(book, sort_keys=True, indent=2) + "\n").encode())
    print(
        "Supplementary views, standalone and in place",
        len(data),
        *(sum(d[i] for d in data) for i in (5, 6, 9, 10)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("home", "project", "bodies", "output"):
        parser.add_argument(arg, type=str if arg == "project" else Path)
    args = parser.parse_args()
    audit(args.home, args.project, args.bodies, args.output)
