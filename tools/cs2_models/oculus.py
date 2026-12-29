"""Expose the chapel's existing round window on the two reviewed source lineages.

Apply in the registered FBX basis before the independent surface partitions.
Keep the original window, room coordinates and thin surround. Match the far
backing to their shared centre. No new texture is needed.
"""

from pathlib import Path
from pack import sha, require

ASSET = "NA_StPaulsChapelTrial_4x6"
MAIN_WIN = "a4d3a54a33ff3e72c7653c8181a30b301ad73045de7e788ab77c08e74ca97621"
# Two project-specific variants of the far backing retain different source FBX metadata.
STAGES = {
    "": (
        "7bc092bd49c59ac92e146eaf870f11dd4f41cda3fc993eb11a4a36a162e2313c",
        "24395e6859cc6d31609a9c08ce59f738516cd08c158a3b6fde27e62dd3a52b5b",
    ),
    "_LOD1": (
        "6341fe0cc2a50c88ec6dfd99566b287174ea7c89cfa430d33a9b16d91b450141",
        "1405f900c5a3946a5fcf8731c25583741b6247042203739611ccf58f7568b73e",
    ),
    "Next": (
        "75c794f457f68665429064a236537b2b6e3151cd2ebf7f0aacf4a1626800832f",
        "0ac46da23b3e7eb5e44c56d5ef554f65682057170ae35d1882f97126d30164d0",
    ),
    "Columbia": (
        "035592efba7e5eb89b8d1407141cc0a3f87e3c5de9d9a25a883e348fee1f2f83",
        "b8fce64d1b8fafacabdf8ab1b5c5a975e9599e3caa0768145997c0d3c23293ba",
    ),
    "_LOD2_Win": (
        "93683208e3b51775cb1b664198d7435fe651e56fa510577d20341ab36a300421",
        "0be6b56ee7ad816fe66cc2cc004c2e3a8c88cbda14e402cb2c890eed6907fc35",
    ),
}
PROOFS = dict(STAGES.values())
CUTS = {
    "": "27d0e863390fd42590098f6991aa97b8cfe49ff5fe37f3c7b355ad36d0c93692",
    "_LOD1": "c8ebfe41fccdaf21d64831620591684b028192a81214e06986c497a7d3f1e48f",
}
MID_WIN = "ac6aa884abfaaa7a2c848151f99e4694277c0b7dbecb26120bc5039efaeed478"
ACTION = "restore_chapel_oculus"


def data(raw):
    from static_fbx import parse_fbx

    doc, _ = parse_fbx(raw)
    geo = doc.one("Objects").one("Geometry")
    return doc, geo


def add(geo, source, chosen, delta):
    import numpy as np
    from surfaces import attribute, streams, topology

    vertices, faces = streams(geo)
    points, tri = streams(source)
    ids, ix = np.unique(tri[chosen], return_inverse=True)
    for kind, name, width in (("Normal", "Normals", 3), ("UV", "UV", 2)):
        layer = geo.one("LayerElement" + kind)
        require(
            layer.one("MappingInformationType").get() == "ByPolygonVertex"
            and layer.one("ReferenceInformationType").get() == "IndexToDirect",
            "Unexpected storage",
        )
        node = layer.one(name)
        table = node.array().reshape(-1, width)
        selected = attribute(source, kind, name, width).reshape(-1, 3, width)[chosen].reshape(-1, width)
        refs = layer.one(name + "Index")
        refs.put(np.concatenate((refs.array(), len(table) + np.arange(len(selected)))))
        node.put(np.concatenate((table, selected)))
    topology(
        geo, np.vstack((vertices, points[ids] + delta)), np.vstack((faces, ix.reshape(-1, 3) + len(vertices)))
    )


def portal(raw, level, donor):
    """Recess the projecting copper roof cap, leaving the authored near window fixed."""
    import numpy as np
    from static_fbx import encode_fbx
    from surfaces import streams

    shift = -0.40
    # Seat the surviving mid-ring edges 4 mm inside the stone face (16.45 m).
    lip = -0.104
    doc, geo = data(raw)
    vertices, faces = streams(geo)
    vertices = vertices.copy()
    if level in ("", "_LOD1"):
        idx = 278 if not level else 274
        tip = faces[idx]
        require(
            np.max(abs(vertices[tip, 1] + 16.75)) < 0.001 and np.ptp(vertices[tip, 0]) > 16, "Green gable"
        )
        vertices[tip, 1] -= shift
        geo.one("Vertices").put(vertices)
        if level:
            front = data(donor)[1]
            points, tri = streams(front)
            xyz = points[tri]
            rad = np.linalg.norm(xyz[:, :, [0, 2]] - [0, 16.6], axis=2)
            ring = (rad.min(1) > 0.97) & (rad.max(1) < 1.43) & (xyz[:, :, 1].max(1) < -16.549)
            require(ring.sum() == 120, "Missing ring")
            add(geo, front, ring, [0, -lip, 0])
    if level == "_LOD2":
        ids = np.unique(faces[-10:])
        require(len(ids) == 12 and np.max(np.abs(vertices[ids, 1] + 16.36)) < 0.001, "Front body disk")
        require(not np.isin(faces[:-10], ids).any(), "Unexpected shared disk vertex")
        vertices[ids, 0] *= 1.42 / 1.6
        vertices[ids, 2] = (vertices[ids, 2] - 15.33) * (1.42 / 1.6) + 16.6
        geo.one("Vertices").put(vertices)
    if level == "_LOD2_Win":
        win = data(donor)[1]
        pts, ix = streams(win)
        xyz = pts[ix]
        circle = (np.linalg.norm(xyz[:, :, [0, 2]] - [0, 16.6], axis=2) < 1.001).all(1) & (
            abs(xyz[:, :, 1] + 16.5) < 0.0001
        ).all(1)
        require(circle.sum() == 18, "Circle not found")
        add(geo, win, circle, [0, 0, 0])
    return encode_fbx(doc)


def verify_aperture(body, window, master, level):
    import numpy as np
    from pane_views import measure as sight, triangles
    from support import points, trace, front_support, DENSE
    from assessment import room_registration
    from coincidence import room_precision, sheet_contact
    from pane_contacts import cuts
    from shapely import polygons, union_all

    panels = triangles(window)
    face = (np.linalg.norm(panels[:, :, :2] - [0, 16.6], axis=2) < 1.001).all(1) & (
        abs(panels[:, :, 2] - 16.5) < 1.0e-4
    ).all(1)
    ids = np.flatnonzero(face)
    require(len(ids) == 18, "Missing circular window")
    results = sight(body, window)
    require(all(results["rays"]), "Window has no exterior witness")
    origin, rays = points(window, True)
    behind = front_support(body, origin, rays, trace(body, origin, rays))
    depths = behind.distance.reshape(-1, len(DENSE))[ids]
    require(
        behind.hit.all() and behind.facing.all() and 0.001 < depths.min() <= depths.max() < 0.141,
        "Oculus not backed",
    )
    # Inspect both meshes for actual crossings down to a 0.1 micron band.
    tri = triangles(body)
    v = panels[ids]
    i, j = np.nonzero(
        ((tri.min(1)[:, None] <= v.max(1)).all(-1)) & ((tri.max(1)[:, None] >= v.min(1)).all(-1))
    )
    require(not len(cuts(tri[i], v[j], 1.0e-7)[0]), "Stone intersects the glazing")
    window_xy = union_all(polygons(v[:, :, :2]))
    keep = (
        (tri[:, :, 2].max(1) > 16.5001)
        & (tri[:, :, 1].max(1) > 15.6)
        & (tri[:, :, 1].min(1) < 17.6)
        & (tri[:, :, 0].min(1) < 1)
        & (tri[:, :, 0].max(1) > -1)
    )
    # Project entire crossing triangles too, which can only lower this clear-area bound.
    cover = union_all(polygons(tri[keep, :, :2]))
    projected = window_xy.difference(cover).area
    require(projected / window_xy.area > 0.95, "Round window covered by roof")
    match = room_registration(master, window)
    require(
        not match["unmatched"]
        and not match["crossed_cells"]
        and match["min_uv_coverage"] > 0.9999
        and match["max_in_plane_m"] < 0.00001,
        "Window registration changed",
    )
    room_precision(window, ASSET + level + "_Win")
    sheet_contact(window, ASSET + level + "_Win")
    return dict(
        faces=ids.tolist(),
        probes=len(ids) * len(DENSE),
        min_support_m=round(float(depths.min()), 7),
        max_support_m=round(float(depths.max()), 7),
        front_clear_lower_m2=round(float(projected), 7),
        pane_m2=round(float(window_xy.area), 7),
        open_faces=len(ids),
        body_crossings=0,
    )


def apply(files, info):
    from geometry import read_mesh, measure

    require(info["asset"] == ASSET and sha(files[ASSET + "_Win"]) == MAIN_WIN, "Unexpected chapel")
    original = files[ASSET]
    master = files[ASSET + "_Win"]
    records = info["meshes"]
    for level in ("", "_LOD1", "_LOD2", "_LOD2_Win"):
        name = ASSET + level
        raw = files[name]
        rec = records[name]
        before = sha(raw)
        require(before in PROOFS and before == rec["output_sha256"], "Unreviewed chapel input " + name)
        result = portal(raw, level, master if level.endswith("_Win") else original)
        require(sha(result) == PROOFS[before], "Unexpected oculus revision")
        profile = measure(read_mesh(result), name)
        require(
            not profile["flags"]
            and all(profile[k] == rec["after"][k] for k in ("min_m", "max_m", "world_linear", "pivot_m")),
            "Unexpected chapel extent",
        )
        note = dict(before=before, after=sha(result), change=profile["triangles"] - rec["after"]["triangles"])
        rec["details"][ACTION] = note
        rec["changes"].append(ACTION)
        rec.update(output_sha256=sha(result), after=profile)
        files[name] = result


def verify(files, info):
    from geometry import read_mesh

    master = read_mesh(files[ASSET + "_Win"])
    for level, count in zip(("", "_LOD1", "_LOD2"), (22712, 11355, 500), strict=True):
        name = ASSET + level
        body = read_mesh(files[name])
        require(len(body.sizes) == count, "Unexpected chapel count")
        windows = read_mesh(files[name + "_Win"])
        require(len(windows.sizes) == (700 if level == "_LOD2" else 423), "Chapel window coverage")
        rec = info["meshes"][name]
        rec["details"][ACTION]["aperture"] = verify_aperture(body, windows, master, level)


def verify_delivery(index, records):
    """Check the aperture proof and both retained room meshes without any modelling dependencies."""
    files = {Path(k).name: v["sha256"] for k, v in index["files"].items()}
    affected = {
        ASSET + level: delta for level, delta in (("", 0), ("_LOD1", 120), ("_LOD2", 0), ("_LOD2_Win", 18))
    }
    signatures = {*CUTS.values(), *(STAGES[k][1] for k in ("Next", "Columbia", "_LOD2_Win"))}
    if not records and signatures.isdisjoint(files.values()):
        return  # Historical candidates predate the repair.
    project = index["project"]
    require(
        project in ("Next", "Columbia") and records.keys() == affected.keys(), "Incomplete chapel evidence"
    )
    require(
        files.get(ASSET + "_Win.fbx") == MAIN_WIN and files.get(ASSET + "_LOD1_Win.fbx") == MID_WIN,
        "Changed chapel glazing",
    )
    for stem, delta in affected.items():
        level = stem.removeprefix(ASSET)
        start, end = STAGES[project if level == "_LOD2" else level]
        r = records[stem]
        require(
            (r["before"], r["after"], r["change"]) == (start, end, delta)
            and r["output"] == CUTS.get(level, end) == files.get(stem + ".fbx"),
            "Chapel lineage changed",
        )
        if level == "_LOD2_Win":
            require("aperture" not in r, "Aperture indexed by body")
            continue
        far = level == "_LOD2"
        sample = r.get("aperture")
        expected = list(range(682, 700)) if far else [16, *range(166, 183)]
        require(
            sample
            and sample["faces"] == expected
            and sample["open_faces"] == 18
            and sample["body_crossings"] == 0
            and sample["probes"] == 18 * 43
            and 0.001 < sample["min_support_m"] <= sample["max_support_m"] < 0.141
            and 0.95 * sample["pane_m2"] < sample["front_clear_lower_m2"] <= sample["pane_m2"] == 3.09017,
            "Invalid chapel aperture",
        )
