"""Measure visible bridge geometry over authored test strips, independently of pathfinding."""

import csv
import json
from io import StringIO

import numpy as np
from shapely import Polygon, box, union_all

from assemblies import assemble
from pack import require, parse, sha

HALF_WIDTH = 0.75
HEADROOM = 2.0
TOL = 0.003
GRID = 0.00001


def straight(half, y, z=0):
    return [(-half, y, z), (half, y, z)]


# Walk-plane vertices in the assembled coordinates. Branches have their own runs.
RUNS = {
    "NA_GardenLink_24m": {"deck": straight(12, 6.4)},
    "NA_GlassGallery_24m": {"deck": straight(12, 6.4)},
    "NA_BrickArcade_16m": {"deck": straight(8, 6.4)},
    "NA_DoubleDeck_24m": {"lower": straight(12, 6.4), "upper": straight(12, 10.6)},
    "NA_HighTruss_32m": {"deck": straight(16, 18)},
    "NA_OpenCanopy_16m": {"deck": straight(8, 5.6)},
    "NA_SkybridgeFoldedRamp_14m": {
        "return": [
            (-7, 0, 2.4),
            (3, 0.5, 2.4),
            (5.1, 0.5, 2.4),
            (5.1, 0.5, -2.4),
            (3, 0.5, -2.4),
            (-7, 1, -2.4),
        ]
    },
    "SkybridgeL12x10_CornerJunction": {"corner": [(-12, 6.4, 0), (0, 6.4, 0), (0, 6.4, -10)]},
    "SkybridgeT24x10_CornerJunction": {"deck": straight(12, 6.4), "spur": [(0, 6.4, 0), (0, 6.4, -10)]},
    "Skybridge20m_ServiceLouver": {"deck": straight(10, 5.6)},
    "NA_SplitLevel_24m": {"rise": [(-12, 6.4, 0), (-10, 6.4, 0), (10, 7.4, 0), (12, 7.4, 0)]},
}


def clipped(vertices, axis, sign, limit):
    """Clip a 3D polygon to one plane. Vertical triangles have zero XZ area but can obstruct."""
    if not len(vertices):
        return vertices
    dist = vertices[:, axis] * sign - limit
    inside = dist >= 0
    if inside.all():
        return vertices
    if not inside.any():
        return vertices[:0]
    result = []
    for i in range(len(vertices)):
        if inside[i - 1] != inside[i]:
            t = dist[i - 1] / (dist[i - 1] - dist[i])
            result.append(vertices[i - 1] + t * (vertices[i] - vertices[i - 1]))
        if inside[i]:
            result.append(vertices[i])
    return np.asarray(result)


def triangles(items):
    for i, (role, mesh) in enumerate(items):
        require(i or role == "", "Missing bridge body")
        key = "body" if i == 0 else role or "prop"
        yield key, i, mesh.position[mesh.indices.reshape(-1, 3)]


def trace(parts, start, end, pad0=False, pad1=False):
    """Intersect each triangle with an inclined test strip. Return geometry evidence in metres."""
    base = np.asarray(start, float)
    delta = np.asarray(end, float) - base
    length = float(np.hypot(delta[0], delta[2]))
    require(length > 0 and np.isfinite([base, delta]).all(), "Empty bridge segment")
    slope = delta[1] / length
    require(not (pad0 or pad1) or abs(slope) < 1e-9, "Extend corners on level landings only")
    x, z = delta[[0, 2]] / length
    basis = np.array([[x, 0, z], [0, 1, 0], [-z, 0, x]])
    low = -HALF_WIDTH if pad0 else 0
    high = length + (HALF_WIDTH if pad1 else 0)
    limits = [(0, 1, low), (0, -1, -high), (2, 1, -HALF_WIDTH), (2, -1, -HALF_WIDTH)]
    floor = []
    closest = None
    lower = {}
    sides = [None, None]
    floor_error = 0

    def to_world(p):
        local = p.copy()
        local[1] += slope * local[0]
        return (base + local @ basis).round(6).tolist()

    for kind, member, xyz in parts:
        q = (xyz - base) @ basis.T
        q[:, :, 1] -= slope * q[:, :, 0]
        take = q[:, :, 1].max(1) >= -0.6
        for axis, sign, value in limits[:2]:
            take &= (sign * q[:, :, axis]).max(1) >= value
        # Use all original surface facets in the vertical band before clipping by width.
        tests = take & (q[:, :, 1].max(1) > TOL + GRID / 2) & (q[:, :, 1].min(1) < HEADROOM)
        for i in np.flatnonzero(tests):
            band = q[i]
            for a, s, c in [*limits[:2], (1, 1, TOL + GRID / 2), (1, -1, -HEADROOM)]:
                band = clipped(band, a, s, c)
                if not len(band):
                    break
            if not len(band):
                continue
            for side, direction in enumerate((-1, 1)):
                cross = direction * band[:, 2]
                if cross.max() >= 0:
                    edge = max(0.0, float(cross.min()))
                    if sides[side] is None or edge < sides[side]:
                        sides[side] = edge
        for axis, sign, value in limits[2:]:
            take &= (sign * q[:, :, axis]).max(1) >= value
        for i in np.flatnonzero(take):
            v = q[i]
            for a, s, c in limits:
                v = clipped(v, a, s, c)
                if not len(v):
                    break
            if not len(v):
                continue
            small, big = v[:, 1].min(), v[:, 1].max()
            if big <= TOL + GRID / 2 and len(v) >= 3 and kind == "body":
                projected = Polygon(v[:, [0, 2]])
                if projected.area > 1e-12 and not projected.exterior.is_ccw:
                    if small >= -TOL - GRID / 2:
                        floor.append(projected)
                        floor_error = max(floor_error, abs(small), abs(big))
                    elif big < -TOL and big - small < GRID:
                        lower.setdefault(round(-float(small), 5), []).append(projected)
            if big <= TOL + GRID / 2:
                continue
            above = clipped(v, 1, 1, TOL)
            point = above[np.argmin(above[:, 1])]
            hit = (float(point[1]), kind, member, int(i), to_world(point))
            if closest is None or hit < closest:
                closest = hit
    surface = union_all(floor, grid_size=GRID)
    gaps = box(low, -HALF_WIDTH, high, HALF_WIDTH).difference(surface, grid_size=GRID)
    missing = []
    for island in getattr(gaps, "geoms", [gaps]):
        if island.area <= 1e-8:
            continue
        a, b, c, d = island.bounds
        missing.append([to_world(np.array([a, 0, b])), to_world(np.array([c, 0, d])), round(island.area, 8)])
    missing.sort()
    backing = None
    if missing:
        for depth in sorted(lower):
            cover = union_all(lower[depth], grid_size=GRID)
            if gaps.difference(cover, grid_size=GRID).area <= 1e-8:
                backing = depth
                break
    hit = None
    if closest is not None:
        h, kind, member, face, world = closest
        hit = dict(height=round(h, 6), mesh=kind, member=member, triangle=face, point=world)
    return dict(
        start=list(start),
        end=list(end),
        length=round(length, 6),
        grade=round(float(slope), 7),
        area=round((high - low) * 2 * HALF_WIDTH, 6),
        max_floor_error=round(float(floor_error), 6),
        missing_area=round(gaps.area, 8),
        gaps=missing,
        backing=backing,
        ceiling=hit,
        blocked=bool(closest and closest[0] < HEADROOM),
        sides=[None if d is None else round(d, 6) for d in sides],
        pads=[bool(pad0), bool(pad1)],
    )


def segments(items, name):
    solids = list(triangles(items))
    runs = {}
    for key, points in RUNS[name].items():
        steps = np.diff(np.array(points)[:, [0, 2]], axis=0)

        def turn(j):
            return 0 < j < len(steps) and np.dot(steps[j - 1], steps[j]) == 0

        runs[key] = [
            trace(solids, p0, p1, turn(j), turn(j + 1)) for j, (p0, p1) in enumerate(zip(points, points[1:]))
        ]
    return runs


def survey(home):
    src = home / "Skybridge"
    build = (src / "build.json").read_bytes()
    placement = (src / "assemblies.json").read_bytes()
    db = parse(build)
    groups = parse(placement)
    require(
        db["project"] == "Skybridge"
        and groups["build_sha256"] == sha(build)
        and set(groups["groups"])
        == set(RUNS)
        == {k for k, f in db["families"].items() if f["kind"] == "bridge"},
        "Different bridge collection",
    )
    out = {}
    for name in sorted(RUNS):
        group = groups["groups"][name]
        proof = {}
        for level in ("", "_LOD1", "_LOD2"):
            items, _, _ = assemble(group, db["families"], home / "Ready/Skybridge", level)
            proof[level or "Main"] = segments(items, name)
            if name == "Skybridge20m_ServiceLouver":
                from geometry import read_mesh

                stem = name + level
                record = db["families"][name]
                raw = (src / "reference" / record["directory"] / (stem + ".fbx")).read_bytes()
                require(sha(raw) == record["meshes"][stem]["input_sha256"], "Missing original bridge sill")
                old = segments([("", read_mesh(raw))], name)["deck"][0]
                current = proof[level or "Main"]["deck"][0]
                require(
                    all(current[k] == old[k] for k in ("gaps", "missing_area", "backing")),
                    "Check sill changes",
                )
                current["same_sill_as"] = sha(raw)
        out[name] = proof
    return dict(
        project="Skybridge",
        width=2 * HALF_WIDTH,
        headroom=HEADROOM,
        plane_tolerance=TOL,
        grid=GRID,
        build_sha256=sha(build),
        assembly_sha256=sha(placement),
        groups=out,
        editor="untested",
    )


def table(study):
    stream = StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        [
            "bridge",
            "tier",
            "route",
            "segment",
            "from_x",
            "from_y",
            "from_z",
            "to_x",
            "to_y",
            "to_z",
            "length_m",
            "signed_grade",
            "strip_width_m",
            "start_pad",
            "end_pad",
            "zone_m2",
            "floor_relief_m",
            "uncovered_m2",
            "uncovered_zones",
            "lower_plate_depth_m",
            "height_m",
            "nearest_mesh",
            "member_index",
            "triangle_index",
            "hit_x",
            "hit_y",
            "hit_z",
            "side_minus_m",
            "side_plus_m",
            "under_2m",
            "same_sill_as_input_sha256",
            "editor",
        ]
    )
    for key, models in sorted(study["groups"].items()):
        for tier in ("Main", "_LOD1", "_LOD2"):
            for name, run in sorted(models[tier].items()):
                for i, p in enumerate(run, 1):
                    extra = p["ceiling"]
                    hit = (
                        [extra["height"], extra["mesh"], extra["member"], extra["triangle"], *extra["point"]]
                        if extra
                        else [""] * 7
                    )
                    writer.writerow(
                        [
                            key,
                            tier,
                            name,
                            i,
                            *p["start"],
                            *p["end"],
                            p["length"],
                            p["grade"],
                            study["width"],
                            *p["pads"],
                            p["area"],
                            p["max_floor_error"],
                            p["missing_area"],
                            len(p["gaps"]),
                            p["backing"],
                            *hit,
                            *p["sides"],
                            p["blocked"],
                            p.get("same_sill_as", ""),
                            study["editor"],
                        ]
                    )
    return stream.getvalue().encode("utf-8-sig")


def evidence(home, create=False):
    from textures import write_once

    study = survey(home)
    for name, data in [
        ("bridge-paths.json", (json.dumps(study, sort_keys=True, indent=2) + "\n").encode()),
        ("bridge-paths.csv", table(study)),
    ]:
        dest = home / "Skybridge" / name
        if create:
            write_once(dest, data)
        require(dest.read_bytes() == data, "Stale bridge survey " + name)
    return study["groups"]
