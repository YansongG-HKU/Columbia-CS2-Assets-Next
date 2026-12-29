"""Verify the CS2 site references against the exported FBX, outside the import roots."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import shapely

from geometry import read_mesh
from pack import parse, require, sha, check_name
from site_sources import CHAPEL, documents, effects, ground, props
from scope import validate_scope

LEVELS = {"Main": "", "LOD1": "_LOD1", "LOD2": "_LOD2"}


def mesh(ready, info, n):
    raw = (ready / check_name(info["directory"]) / (n + ".fbx")).read_bytes()
    require(sha(raw) == info["meshes"][n]["output_sha256"], n)
    return read_mesh(raw)


def faces(m):
    return m.position[m.indices.reshape(-1, 3)]


def roof_or_curb(poly, m, plan):
    pts = faces(m)
    sample = pts[np.abs(pts[:, :, 1] - plan["curb"]).max(1) < 0.0001]
    cover = shapely.union_all(shapely.polygons(sample[:, :, [0, 2]]))
    miss = poly.boundary.difference(cover.buffer(0.001))
    intersect = poly.intersection(cover).area
    return dict(
        triangles=len(sample),
        level_area_m2=cover.area,
        unmatched_perimeter_m=miss.length,
        contact_area_m2=intersect,
    )


def verify_beds(ready, info, plan):
    # In the source documents the XY drawing plane is Blender's. FBX is Y up.
    patches = [shapely.Polygon(np.array(points) * [1.0, -1.0]) for points in plan["beds"]]
    poly = shapely.union_all(patches)
    lot = shapely.Polygon(np.array(plan["lot"]) * [1.0, -1.0])
    require(
        poly.is_valid
        and lot.covers(poly)
        and abs(poly.area - plan["area"]) < 0.00001
        and abs(sum(p.area for p in patches) - poly.area) < 0.00001,
        "Invalid grass footprint",
    )
    if plan.get("external"):
        data = plan["external"]
        lawn = shapely.Polygon(np.array(data["polygon"]) * [1.0, -1.0])
        require(
            lawn.is_valid and lot.disjoint(lawn) and abs(data["area"] - lawn.area) < 0.0001,
            "A terrain reference should be separate from the building lot",
        )
    out = {}
    for key, suffix in LEVELS.items():
        stem = plan["asset"] + suffix
        reading = out[key] = roof_or_curb(poly, mesh(ready, info, stem), plan)
        if plan["raised"]:
            top = faces(mesh(ready, info, stem + "_Gra"))
            above = shapely.union_all(shapely.polygons(top[:, :, [0, 2]]))
            reading.update(
                grass_delta_m2=above.symmetric_difference(poly).area,
                max_height_error_m=float(abs(top[:, :, 1] - plan["height"]).max()),
            )
            require(
                reading["grass_delta_m2"] < 0.001
                and reading["max_height_error_m"] < 0.0001
                and abs(poly.area - reading["contact_area_m2"]) < 0.001,
                "Raised planter alignment",
            )
        elif suffix != "_LOD2":
            require(
                reading["unmatched_perimeter_m"] < 0.001 and reading["contact_area_m2"] < 0.001,
                "Ground border drift " + stem + " " + str(reading),
            )
        else:
            require(not reading["triangles"], "Unexpected far curb, reassess terrain guidance")
    return dict(perimeter_m=poly.length, lot_m2=lot.area, levels=out)


def emission(ready, info, anchors):
    out = {}
    points = np.asarray([a["local"] for a in anchors])
    for key, s in LEVELS.items():
        stem = info["asset"] + s
        body = mesh(ready, info, stem)
        tex = info["textures"][stem + "_Emissive.png"]
        path = ready / check_name(tex["path"])
        require(sha(path.read_bytes()) == tex["output_sha256"], "Stale lamp map")
        with Image.open(path) as im:
            pixels = np.asarray(im.convert("RGB"))
        uv = body.uv.reshape(-1, 3, 2).mean(1)
        x, y = np.clip((uv * len(pixels)).astype(int), 0, len(pixels) - 1).T
        on = pixels[len(pixels) - 1 - y, x].max(1) > 0
        tri = faces(body)
        samples = tri[on].mean(1)
        distance = np.linalg.norm(samples[:, None, :] - points[None, :, :], axis=2)
        owner = distance.argmin(1)
        readings = []
        for i, point in enumerate(points):
            cloud = samples[owner == i]
            require(len(cloud) > 0, "No emitting triangles for " + stem)
            center = (cloud.min(0) + cloud.max(0)) * 0.5
            error = float(np.linalg.norm(center - point))
            # A local diagnostic for these five fixtures, not an engine rule.
            require(error <= 0.03, "Unexpected light anchor offset " + stem)
            readings.append(dict(faces=len(cloud), center=center.tolist(), center_error_m=error))
        out[key] = dict(samples=len(tri), nonblack_centroids=int(on.sum()), anchors=readings)
    return out


def check_clearance(site, building, prop_root, prop, offset):
    import itertools
    from support import trace

    shift = np.asarray(offset)
    result = {}
    for key, suffix in LEVELS.items():
        item = mesh(prop_root, prop, prop["asset"] + suffix)
        lo, hi = item.position.min(0), item.position.max(0)
        require(abs(lo[1]) < 0.0001 and hi[1] > 0, "Unexpected prop base")
        start = np.array(list(itertools.product(*[np.linspace(0.9 * lo[i], 0.9 * hi[i], 7) for i in (0, 2)])))
        origin = np.column_stack([start[:, 0], np.full(len(start), -0.03), start[:, 1]])
        hit = trace(item, origin, np.tile([0.0, 1.0, 0.0], (len(start), 1)))
        base = int((hit.hit & (abs(hit.distance - 0.03) < 0.001)).sum())
        # Projection of each triangle intersecting the vertical prop range.
        # Including the entire triangle makes this a conservative test.
        hull = shapely.box(*(lo + shift)[[0, 2]], *(hi + shift)[[0, 2]])
        distances = []
        for kind in ("", "_Win", "_Gls", "_Wat", "_Gra"):
            n = building["asset"] + suffix + kind
            if n not in building["meshes"]:
                continue
            tri = faces(mesh(site, building, n))
            take = (tri[:, :, 1].max(1) > 0.001) & (tri[:, :, 1].min(1) < hi[1] + shift[1] + 0.001)
            if take.any():
                footprint = shapely.convex_hull(shapely.multipoints(tri[take][:, :, [0, 2]]))
                distances.append(float(shapely.distance(footprint, hull).min()))
        distance = min(distances)
        result[key] = dict(
            base_on_grade=base,
            base_probes=len(origin),
            height_m=float(hi[1] - lo[1]),
            low_m=(lo + shift).tolist(),
            high_m=(hi + shift).tolist(),
            min_projected_clearance_m=distance,
            clear_of_building=distance > 0.001,
        )
    return result


def generate(home, repos):
    docs, refs = documents(home, repos)
    builds = {}
    sources = {}
    for p in repos:
        raw = (home / p / "build.json").read_bytes()
        builds[p] = parse(raw)
        validate_scope(home / p, builds[p])
        sources[p] = sha(raw)
    plans = ground(docs)
    fixtures = effects(docs)
    candidates = props(docs)
    results = {}
    for p, b in builds.items():
        ready = home / "Ready" / p
        for name, info in b["families"].items():
            row = {}
            if name in plans:
                plan = plans[name]
                beds = verify_beds(ready, info, plan)
                row.update(plan=plan, ground=beds, props={})
                print("Ground", p, name, round(beds["perimeter_m"], 2), flush=True)
                for prop, pose in candidates.items():
                    if pose["parent"] != name:
                        continue
                    obj = builds["Columbia"]["families"][prop]
                    placement = check_clearance(ready, info, home / "Ready" / "Columbia", obj, pose["offset"])
                    require(
                        all(
                            v["clear_of_building"] and v["base_on_grade"] == v["base_probes"] == 49
                            for v in placement.values()
                        ),
                        "Placement drift " + prop,
                    )
                    row["props"][prop] = dict(**pose, checks=placement)
                    print(
                        "Prop",
                        p,
                        name,
                        prop,
                        [round(c["min_projected_clearance_m"], 4) for c in placement.values()],
                        [c["base_on_grade"] for c in placement.values()],
                        flush=True,
                    )
            if name in fixtures:
                row.update(lights=fixtures[name], emission=emission(ready, info, fixtures[name]))
                print(
                    "Fixture",
                    p,
                    name,
                    [fixture["nonblack_centroids"] for fixture in row["emission"].values()],
                    flush=True,
                )
            if row:
                results[p + "/" + name] = row
    require(
        sum("plan" in d for d in results.values()) == len(plans) + 1
        and "Next/" + CHAPEL in results
        and "Columbia/" + CHAPEL in results
        and sum(len(d.get("lights", [])) for d in results.values()) == 13
        and sum(len(d.get("props", [])) for d in results.values()) == 5,
        "Incomplete site coverage",
    )
    result = dict(
        builds=sources,
        references=refs,
        models=results,
        coordinates="source XYZ to FBX X,Z,-Y in metres",
        editor="untested",
    )
    (home / "site-plans.json").write_text(
        json.dumps(result, sort_keys=True, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("home", "next_repo", "columbia_repo", "penn_repo"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    generate(args.home, dict(Next=args.next_repo, Columbia=args.columbia_repo, Penn=args.penn_repo))
