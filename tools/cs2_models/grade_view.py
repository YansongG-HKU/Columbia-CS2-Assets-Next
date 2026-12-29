"""Measure Y=0 evidence on building bodies, without assuming a game foundation outcome."""

from io import StringIO
import csv
import json

import numpy as np
import shapely

from pack import check_name, require, sha
from geometry import read_mesh


TOL = 1e-5  # Same metres and strict comparison as assessment.placement
WIDE = 1e-4  # Secondary check matching the 0.1 mm placement contact band
GRID = 1e-6
LEVELS = ("Main", "LOD1", "LOD2")
TAGS = ("b0", "b1", "b2", "a0", "a1", "a2")
HEADER = (
    "project asset version tier body fbx_sha256 triangles min_y_m max_y_m "
    "level_faces downward_level_faces downward_union_m2 lost_from_main_m2 added_to_main_m2 "
    "lost_from_input_m2 added_to_input_m2 crossing_faces down_within_01mm union_within_01mm_m2 "
    "min_x_at_grade_m max_x_at_grade_m min_z_at_grade_m max_z_at_grade_m "
    "segments overlay_sha256 editor"
).split()


def union(tri):
    if not len(tri):
        return shapely.Polygon()
    shape = shapely.union_all(shapely.polygons(tri[:, :, [0, 2]]), grid_size=GRID)
    require(shape.is_valid, "Invalid floor projection")
    return shape


def measure(tri):
    """Return an on-grade trace and the union of downward caps, not the whole building footprint."""
    require(
        tri.ndim == 3 and tri.shape[1:] == (3, 3) and len(tri) and np.isfinite(tri).all(), "Invalid triangles"
    )
    y = tri[:, :, 1]
    at = np.abs(y) < TOL
    flat = at.all(1)
    side = np.where(at, 0, np.sign(y))
    through = (side.min(1) < 0) & (side.max(1) > 0)
    crossing = (y.min(1) < -TOL) & (y.max(1) > TOL)
    underside = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 1] < 0
    down = flat & underside
    wide = (np.abs(y) <= WIDE).all(1) & underside
    area = union(tri[down])
    larger = area if np.array_equal(wide, down) else union(tri[wide])
    # Use the perimeter of coplanar patches, never their triangulation diagonals.
    border = union(tri[flat]).boundary
    segments = set()

    def emit(a, b):
        # Display only. All measured extents and polygon operations precede 0.1 mm quantization.
        p, q = sorted((tuple(round(float(v) * 10000) for v in point) for point in (a, b)))
        if p != q:
            segments.add(p + q)

    for line in shapely.get_parts(border):
        xy = list(line.coords)
        for a, b in zip(xy, xy[1:]):
            emit(a, b)
    on = tri[at][:, [0, 2]].tolist()
    for i in np.flatnonzero((at.any(1) & ~flat) | through):
        end = tri[i, at[i]][:, [0, 2]].tolist()
        for a, b in ((0, 1), (1, 2), (2, 0)):
            if side[i, a] * side[i, b] < 0:
                t = y[i, a] / (y[i, a] - y[i, b])
                cut = (tri[i, a] * (1 - t) + tri[i, b] * t)[[0, 2]].tolist()
                end.append(cut)
                on.append(cut)
        require(len(end) in {1, 2}, "Inconsistent section")
        if len(end) == 2:
            emit(*end)
    bounds = None
    if on:
        pts = np.asarray(on)
        bounds = [round(float(x), 6) for x in np.stack((pts.min(0), pts.max(0))).T.ravel()]
    data = dict(
        height=[round(float(y.min()), 7), round(float(y.max()), 7)],
        bounds=bounds,
        flat=int(flat.sum()),
        crossing=int(crossing.sum()),
        down=np.flatnonzero(down).tolist(),
        wideDown=int(wide.sum()),
        wideArea=round(float(larger.area), 6),
        area=round(float(area.area), 6),
        lines=[list(v) for v in sorted(segments)],
    )
    return data, area


def diff(before, after):
    return [
        round(float(shapely.difference(a, b, grid_size=GRID).area), 6)
        for a, b in ((before, after), (after, before))
    ]


def compare(layers):
    require(set(layers) == set(TAGS), "Expected three input and three candidate bodies")
    info = {}
    for tag in TAGS:
        item, area = layers[tag]
        info[tag] = dict(
            item,
            vsMain=diff(layers[tag[0] + "0"][1], area),
            vsInput=diff(layers["b" + tag[1]][1], area),
        )
    return info


def body_ref(frame):
    bodies = [spec for spec in frame["meshes"] if spec["kind"] == "Body"]
    require(len(bodies) == 1, "Missing or duplicate building body")
    return bodies[0]


def inspect(home, project, entry, frames, manifest):
    if entry["kind"] != "building":
        return {}
    from preview import original

    original_paths = original(entry, home / project, manifest)[0]
    folder = home / "Ready" / project / check_name(entry["directory"])
    layers = {}
    for tag in TAGS:
        body = body_ref(frames[tag])
        name = check_name(body["name"])
        raw = (original_paths[name] if tag[0] == "b" else folder / (name + ".fbx")).read_bytes()
        require(sha(raw) == body["sha256"], "Changed ground input " + name)
        mesh = read_mesh(raw)
        tri = mesh.position[mesh.indices[mesh.triangles()]]
        require(len(tri) == body["triangles"], "Triangle order mismatch")
        data, area = measure(tri)
        layers[tag] = dict(data, body=body["sha256"]), area
    return compare(layers)


def row(d, tag, item):
    body = body_ref(d["frames"][tag])
    level = int(tag[1])
    ids = item["down"]
    limits = item["bounds"]
    count = body["triangles"]
    require(
        item["body"] == body["sha256"] and body["name"] == d["asset"] + ("_LOD" + tag[1] if level else ""),
        "Wrong body for ground trace",
    )
    require(
        ids == sorted(set(ids))
        and all(type(i) is int and 0 <= i < count for i in ids)
        and len(ids) <= item["flat"] <= count
        and len(ids) <= item["wideDown"] <= count
        and item["area"] <= item["wideArea"] + 0.0001
        and 0 <= item["crossing"] <= count - item["flat"],
        "Invalid contact face numbers",
    )
    require(
        limits is None or len(limits) == 4 and limits[0] <= limits[1] and limits[2] <= limits[3],
        "Invalid contact interval",
    )
    require(
        all(len(seg) == 4 and all(type(t) is int for t in seg) for seg in item["lines"]),
        "Invalid contact lines",
    )
    for reference, field in (("b" + tag[1], "vsInput"), (tag[0] + "0", "vsMain")):
        lost, gained = item[field]
        original = d["ground"][reference]["area"]
        require(
            min(item["area"], original, lost, gained) >= 0
            and lost <= original + 0.0001
            and gained <= item["area"] + 0.0001
            and abs(original - lost + gained - item["area"]) <= 0.0001,
            "Inconsistent ground area",
        )
    stamp = sha(json.dumps(item, sort_keys=True, separators=(",", ":")).encode())
    return [
        d["project"],
        d["asset"],
        "input" if tag[0] == "b" else "candidate",
        LEVELS[level],
        body["name"],
        body["sha256"],
        count,
        *item["height"],
        item["flat"],
        len(ids),
        item["area"],
        *item["vsMain"],
        *item["vsInput"],
        item["crossing"],
        item["wideDown"],
        item["wideArea"],
        *(limits or [""] * 4),
        len(item["lines"]),
        stamp,
        "untested",
    ]


def table(home, pages):
    from orbit_groups import descriptor

    out = StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(HEADER)
    totals = {}
    for key, meta in sorted(pages["models"].items()):
        require(meta["path"] == "spatial/" + check_name(key) + ".html", key)
        d = descriptor(home / meta["path"])
        require(d["id"] == key == d["project"] + "/" + d["asset"], key)
        if not d["ground"]:
            continue
        require(set(d["ground"]) == set(TAGS), "Incomplete grade evidence")
        summary = {}
        for tag in TAGS:
            item = d["ground"][tag]
            writer.writerow(row(d, tag, item))
            if tag[0] == "a":
                summary[tag] = dict(
                    down=len(item["down"]),
                    wideDown=item["wideDown"],
                    wideArea=item["wideArea"],
                    area=item["area"],
                    crossing=item["crossing"],
                    flat=item["flat"],
                    bounds=item["bounds"],
                    vsMain=item["vsMain"],
                )
        totals[key] = summary
    return out.getvalue().encode("utf-8-sig"), totals
