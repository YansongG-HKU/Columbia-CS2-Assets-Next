"""Audit adjacent components. Export optional wall changes only for measured placements.

None of these variants belongs in a standalone family. Clipping a local
wall against a neighbour is valid only with the neighbour's exact transform,
body, alpha coverage, texture and selection of source assembly.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from PIL import Image
import shapely

from assemblies import assemble, turn
from assembly_contacts import compare, inspect
from depth_check import correspondence
from geometry import read_mesh
from pack import check_name, parse, require, sha
from retopology import backing
from scope import validate_scope
from surface_split import Body, layer_weights
from textures import write_once

LEVELS = ("", "_LOD1", "_LOD2")
PLAN = Path(__file__).with_name("joint-plans.json")


def maps_for(colors, bodies):
    maps = dict(zip(bodies, [m for m in colors if m is not None], strict=True))
    for m in maps.values():
        require(
            m.ndim == 3 and m.shape[2] == 3 and m.shape[0] == m.shape[1] and m.dtype == np.uint8,
            "RGB square required",
        )
    return maps


def guarded_cover(t, mask, uv, face, pad=4):
    """Require an opaque texel margin around a witnessed, virtual cover.

    Only the intersecting polygon is used. A partially transparent face may
    never act as an opaque occluder outside its expanded, verified region.
    """
    n = np.cross(t[1] - t[0], t[2] - t[0])
    flat = np.delete(np.arange(3), np.abs(n).argmax())
    xy = t[:, flat]
    poly = shapely.intersection(shapely.Polygon(xy), shapely.Polygon(face[:, flat]))
    require(poly.area > 1.0e-10, "No supported masked overlap")
    coords = shapely.get_coordinates(poly)
    points = layer_weights(xy, coords) @ uv * mask.shape[0]
    a, b = np.floor(points.min(0)).astype(int) - pad
    u, v = np.ceil(points.max(0)).astype(int) + pad
    require(
        mask.ndim == 2
        and mask.shape[0] == mask.shape[1]
        and 0 <= a < u <= mask.shape[1]
        and 0 <= b < v <= mask.shape[0]
        and mask[b:v, a:u].min() == 255,
        "No opaque margin on adjacent chart",
    )
    return [int(z) for z in (a, b, u, v)]


def joint(name, level, plan, group, bodies, db, root):
    info = db[name]
    rec = group["members"][name]
    r = turn(rec["quarter_turns"])
    offset = rec["offset_m"]
    stem = name + level
    path = check_name(info["directory"] + "/" + stem + ".fbx")
    binary = (root / path).read_bytes()
    require(sha(binary) == plan["neighbors"][name], "Standalone body changed")
    raw = read_mesh(binary)
    src = bodies[name]
    require(
        np.array_equal(raw.indices, src.indices)
        and np.array_equal(raw.position @ r + offset, src.position)
        and np.array_equal(raw.uv, src.uv)
        and np.array_equal(raw.normal @ r, src.normal),
        "Do not cut a virtual panel",
    )
    worker = Body(binary, raw)
    worker.stabilize = True
    worker.trim_fragments = True
    cuts = []
    changes = plan["cuts"][name]
    support = {}
    virtual = []
    for i, neighbors in changes["operations"]:
        require(type(i) is int and 0 <= i < len(raw.sizes) and neighbors, "Unexpected face")
        adjacent = []
        for key, index in neighbors:
            require(
                key in bodies
                and key not in plan["cuts"]
                and type(index) is int
                and 0 <= index < len(bodies[key].sizes),
                "Cannot trim against a moving or absent surface",
            )
            other = bodies[key]
            near = other.position[other.indices.reshape(-1, 3)[index]]
            adjacent.append((near - offset) @ r.T)
            if key not in support:
                pose = group["members"][key]
                q = turn(pose["quarter_turns"])
                old = root / db[key]["directory"] / (key + level + ".fbx")
                fb = old.read_bytes()
                require(sha(fb) == plan["neighbors"][key], "Adjacent model changed")
                local = read_mesh(fb)
                positions = local.position @ q + pose["offset_m"]
                if np.array_equal(local.indices, other.indices) and np.array_equal(positions, other.position):
                    ids = np.arange(len(local.sizes))
                else:
                    ids = correspondence(replace(local, position=positions, normal=local.normal @ q), other)
                support[key] = ids
            if support[key][index] < 0:
                tex = db[key]["textures"][key + level + "_BaseColor.png"]
                file = root / tex["path"]
                require(
                    tex["after"].get("clipped") and sha(file.read_bytes()) == tex["output_sha256"],
                    "Unknown masked face",
                )
                with Image.open(file) as image:
                    mask = np.asarray(image.getchannel("A"))[::-1]
                box = guarded_cover(
                    near, mask, other.uv.reshape(-1, 3, 2)[index], src.position[src.indices.reshape(-1, 3)[i]]
                )
                virtual.append(dict(member=key, expanded_face=index, target_face=i, opaque_box=box, pad=4))
        cuts.append(worker.adjacent([i], adjacent))
    blob, m, measure, stats = worker.write(binary, stem, cuts)
    require(sha(blob) == changes["after"], "Unexpected FBX contents " + stem)
    win = stem + "_Win"
    layers = []
    if win in info["meshes"]:
        fb = (root / info["directory"] / (win + ".fbx")).read_bytes()
        require(sha(fb) == info["meshes"][win]["output_sha256"], "Window changed")
        layers.append(read_mesh(fb))
    evidence = dict(
        path=path,
        stem=stem,
        asset=name,
        before=sha(binary),
        after=sha(blob),
        size=len(blob),
        original=len(raw.sizes),
        triangles=len(m.sizes),
        vertices=measure["vertices"],
        stats=stats,
        masked=virtual,
        windows=backing(raw, m, layers),
    )
    return blob, replace(m, position=m.position @ r + offset, normal=m.normal @ r), evidence


def layer(key, level, group, db, ready, plan, dest, bridge):
    items, colors, bodies = assemble(group, db, ready, level)
    maps = maps_for(colors, bodies)
    del items, colors
    choices = list(plan["cuts"]) if plan else []
    before, initial = inspect(bodies, maps, bridge, bodies)
    require(not initial, "Member conflict before joints " + key + level)
    print(key, level or "Main", "contacts", len(before["pairs"]), "initial", before["conflict"], flush=True)
    require(bool(before["conflict"]) == bool(plan), "Review unexpected contact in " + key + level)
    if not plan:
        return dict(before=before, edits={})
    position = {k: dict(yaw=v["quarter_turns"], shift=v["offset_m"]) for k, v in group["members"].items()}
    expected = {k: db[k]["meshes"][k + level]["output_sha256"] for k in group["members"]}
    require(
        group["compatible"]
        and group["sha256"] == plan["scene"]
        and position == plan["position"]
        and plan["neighbors"] == expected
        and set(choices) <= set(bodies),
        "Position or revision drift",
    )
    result = bodies.copy()
    edits = {}
    for name in choices:
        data, result[name], report = joint(name, level, plan, group, bodies, db, ready)
        edits[name] = report
        write_once(dest / key / report["path"], data)
    after, remaining = inspect(result, maps, bridge, result)
    require(after["conflict"] == 0, "Adjacent conflict remains in " + key + level)
    require(remaining <= initial, "New within-member collision in " + key + level)
    checks = compare(bodies, result)
    print(
        "Verified",
        key + level,
        "edits",
        len(edits),
        "remaining",
        after["conflict"],
        "preexisting within-body",
        len(remaining),
        flush=True,
    )
    return dict(before=before, after=after, edits=edits, comparison=checks)


def study(home, project):
    folder = home / project
    bridge = project == "Skybridge"
    ready = home / "Ready" / project
    placements = folder / "assemblies.json"
    doc = parse(placements.read_bytes())
    build = folder / "build.json"
    db = parse(build.read_bytes())
    validate_scope(folder, db)
    require(doc["build_sha256"] == sha(build.read_bytes()) and db["project"] == project, "Revision mismatch")
    plans = {}
    if not bridge:
        listing = parse(PLAN.read_bytes())
        require(
            project == listing["project"] == "Chicago" and listing["revision"] == db["revision"],
            "Plan revision",
        )
        plans = listing["layers"]
    require(len(doc["groups"]) == (11 if bridge else 18), "Incomplete assemblies")
    seen = set()
    result = {}
    for key, group in doc["groups"].items():
        require(check_name(key) == key and "/" not in key, "Bad assembly key")
        rows = {}
        for level in LEVELS:
            plan = plans.get(key + level)
            if plan:
                seen.add(key + level)
            rows[level or "Main"] = layer(
                key, level, group, db["families"], ready, plan, folder / "joint-options", bridge
            )
        record = dict(layers=rows)
        if not bridge:
            record.update(
                scene=group["sha256"],
                placement={
                    k: dict(
                        yaw=v["quarter_turns"], shift=v["offset_m"], directory=db["families"][k]["directory"]
                    )
                    for k, v in group["members"].items()
                },
            )
            for name in group["members"]:
                sizes = []
                for level in LEVELS:
                    tier = rows[level or "Main"]
                    old = db["families"][name]["meshes"][name + level]["after"]["triangles"]
                    sizes.append(tier["edits"].get(name, {}).get("triangles", old))
                require(sizes[1] * 2 < sizes[0] and sizes[2] <= 500, "Assembly LOD budget " + name)
        result[key] = record
    require(set(plans) == seen, "Incomplete joint plan")
    data = dict(
        project=project,
        revision=db["revision"],
        assembly_sha256=sha(placements.read_bytes()),
        plan_sha256=sha(PLAN.read_bytes()) if plans else None,
        groups=result,
        editor="untested",
        residual_context=doc.get("residual_context", {}),
    )
    write_once(folder / "assembly-joins.json", (json.dumps(data, indent=2, sort_keys=True) + "\n").encode())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("home", type=Path)
    cli.add_argument("project", choices=("Chicago", "Skybridge"))
    study(**vars(cli.parse_args()))
