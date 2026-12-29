"""Remove registered LOD2_Win faces fully enclosed in opaque, outward shells.

The table refers to source triangle order immediately before this final operation.
It never authorizes clipping a partially obscured pane or translating a window.
"""

import json
from pathlib import Path

from pack import parse, require, sha

ACTION = "remove_enclosed_lod2_windows"
PLANS = parse(Path(__file__).with_name("window-cull.json").read_bytes())


def positions(raw, mesh):
    """Test full coordinates, local float32, world float32 and both roundings."""
    import numpy as np
    from static_fbx import parse_fbx
    from surfaces import streams
    from pane_views import triangles

    geo = parse_fbx(raw)[0].one("Objects").one("Geometry")
    local, faces = streams(geo)
    require(np.array_equal(faces.ravel(), mesh.indices), "Unrecognized triangle order")
    xyz = triangles(mesh)
    linear = np.asarray(mesh.info["world_linear"])
    offset = mesh.position - local @ linear
    require(np.max(np.ptp(offset, axis=0)) < 1.0e-8, "Unexpected transform")

    def rounded(array):
        return array.astype(np.float32).astype(np.float64)

    reduced = (rounded(local) @ linear + offset[0])[faces]
    return xyz, reduced, rounded(xyz), rounded(reduced)


def proof(body, win, plan):
    import numpy as np
    from geometry import read_mesh
    from pane_views import enclosed
    from exposure import exterior_witnesses

    solid = read_mesh(body)
    pane = read_mesh(win)
    shells = []
    for triangles, windows in zip(positions(body, solid), positions(win, pane), strict=True):
        covers = enclosed(triangles, windows, list(range(len(windows))))
        shells.append({(i, j, n): depth for i, j, n, depth in covers})
    identical = sorted(set.intersection(*(set(s) for s in shells)))
    faces = sorted({face for face, *_ in identical})
    require(faces and faces == plan["remove"] and len(faces) < len(pane.sizes), "Different enclosed panes")
    require(not exterior_witnesses(solid, pane, faces), "Enclosure contradicted by open ray")
    # The quantitative area in the report uses the original, unrounded FBX positions.
    tri = pane.position[pane.indices.reshape(-1, 3)[faces]]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    keep = ~np.isin(np.arange(len(windows)), faces)
    record = dict(
        before=plan["before"],
        after=plan["after"],
        body=plan["body"],
        main=plan["main"],
        color=plan["color"],
        original=len(keep),
        retained=int(keep.sum()),
        removed=len(faces),
        area_m2=round(float(area.sum()), 9),
        enclosures=[[i, j, n, min(s[i, j, n] for s in shells)] for i, j, n in identical],
    )
    return keep, record


def opaque(record):
    """Pillow yields tuple ranges, the same data in build.json uses JSON arrays."""
    bands = record["range"]
    return not record["clipped"] and (
        (record["mode"] == "RGB" and len(bands) == 3)
        or (record["mode"] == "RGBA" and len(bands) == 4 and tuple(bands[3]) == (255, 255))
    )


def apply(streams, info, asset):
    stem = asset + "_LOD2"
    if stem not in PLANS:
        return
    import numpy as np
    from assessment import room_registration
    from geometry import measure, read_mesh
    from static_fbx import parse_fbx, encode_fbx
    from surfaces import retain
    from pane_views import triangles
    from coincidence import room_precision, sheet_contact

    win = stem + "_Win"
    plan = PLANS[stem]
    rec = info["meshes"][win]
    raw = streams[win]
    body = streams[stem]
    main = streams[asset + "_Win"]
    tex = info["textures"][stem + "_BaseColor.png"]
    rgba = tex["after"]
    require(
        sha(raw) == plan["before"] == rec["output_sha256"]
        and sha(body) == plan["body"]
        and sha(main) == plan["main"]
        and tex["output_sha256"] == plan["color"]
        and opaque(rgba),
        "Unregistered or transparent wall " + stem,
    )
    keep, note = proof(body, raw, plan)
    doc, _ = parse_fbx(raw)
    retain(doc.one("Objects").one("Geometry"), keep)
    result = encode_fbx(doc)
    require(sha(result) == plan["after"], "Unexpected window reconstruction " + stem)
    old = read_mesh(raw)
    new = read_mesh(result)
    corners = keep.repeat(3)
    require(
        np.array_equal(triangles(new), triangles(old)[keep])
        and np.array_equal(new.uv, old.uv[corners])
        and np.array_equal(new.normal, old.normal[corners]),
        "Unrelated window changed",
    )
    room_precision(new, win)
    sheet_contact(new, win)
    match = room_registration(read_mesh(main), new)
    require(
        not match["unmatched"] and not match["crossed_cells"] and match["min_uv_coverage"] > 0.99,
        "Lost registration with main room surface",
    )
    profile = measure(new, win)
    require(
        not profile["flags"]
        and profile["triangles"] == note["retained"]
        and all(profile[k] == rec["after"][k] for k in ("min_m", "max_m", "world_linear", "pivot_m")),
        "Window bounds or basis changed",
    )
    rec["details"][ACTION] = note
    rec["changes"].append(ACTION)
    rec.update(after=profile, output_sha256=sha(result))
    streams[win] = result


def report(build):
    visible = {}
    for family in build["families"].values():
        for name, mesh in family["meshes"].items():
            note = mesh["details"].get(ACTION)
            require(
                mesh["changes"].count(ACTION) == int(note is not None), name + " missing cull information"
            )
            if note is None:
                continue
            stem = name.removesuffix("_Win")
            require(
                name.endswith("_LOD2_Win")
                and stem in PLANS
                and stem not in visible
                and mesh["changes"][-1] == ACTION
                and mesh["output_sha256"] == note["after"]
                and mesh["after"]["triangles"] == note["retained"]
                and family["textures"][stem + "_BaseColor.png"]["output_sha256"] == note["color"],
                "Unregistered LOD2 pane change",
            )
            visible[stem] = note
    project = build["project"]
    validate(project, visible)
    return visible


def validate(project, records):
    expected = {k: v for k, v in PLANS.items() if v["project"] == project}
    require(expected.keys() == records.keys(), "Missing enclosed-window check")
    for name, plan in expected.items():
        rec = records[name]
        n = rec["original"]
        require(
            sha(json.dumps(rec, sort_keys=True, separators=(",", ":")).encode()) == plan["proof_sha256"]
            and all(rec[k] == plan[k] for k in ("body", "before", "main", "after", "color"))
            and rec["removed"] == len(plan["remove"]) == n - rec["retained"]
            and n > rec["retained"] > 0
            and rec["area_m2"] > 0
            and sorted({a[0] for a in rec["enclosures"]}) == plan["remove"]
            and all(
                0 <= i < n and 0 <= j and 4 <= size <= 500 - j and 0.0001 <= gap < 1e5
                for i, j, size, gap in rec["enclosures"]
            ),
            "Different enclosure proof " + name,
        )


def verify_delivery(index, records):
    files = {Path(k).name: r["sha256"] for k, r in index["files"].items()}
    project = index["project"]
    if not records and not any(
        r["project"] == project and files.get(stem + "_Win.fbx") == r["after"] for stem, r in PLANS.items()
    ):
        return
    validate(project, records)
    for stem, rec in records.items():
        require(
            files[stem + ".fbx"] == rec["body"]
            and files[stem + "_Win.fbx"] == rec["after"]
            and files[stem.removesuffix("_LOD2") + "_Win.fbx"] == rec["main"]
            and rec["color"] in files.values(),
            "Enclosed-window evidence not bound to payload",
        )
