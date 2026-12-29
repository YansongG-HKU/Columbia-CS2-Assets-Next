"""Reproduce a visible sample for each repaired neighbouring pair and retain its position."""

import argparse
import json
from pathlib import Path

import numpy as np

from assemblies import assemble
from assembly_contacts import buffers, cross, views
from assembly_finish import maps_for, PLAN
from depth_check import sample
from lod import project, raster
from pack import parse, require, sha
from surface_split import layer_weights
from textures import write_once


def find_points(bodies, maps, wanted):
    pairs = [(a, b, p) for a, b, p in cross(bodies) if a + "+" + b in wanted]
    xyz, faces, norm, uv, mask, planned = buffers(bodies, pairs)
    require({k for a, b, k, v in planned} == wanted and wanted, "Unmatched contact")
    records = {}
    for res, angles in sorted(views(), key=lambda row: -row[0]):
        for az, el in angles:
            screen = project(xyz, az, el, res)
            _, depth = raster(screen, faces, mask, res)
            for (a, b, key, hits), (_, _, local) in zip(planned, pairs, strict=True):
                if key in records:
                    continue
                counts = sample(screen, faces, uv, norm, maps[a], depth, hits, 0.00025, maps[b])
                if not (counts[4] & 6).any():
                    continue
                i = int(np.argmax(counts[1] + counts[2]))
                match = sample(screen, faces, uv, norm, maps[a], depth, hits[i : i + 1], 0.00025, maps[b])
                cast = np.argwhere(match[4] & 6)
                y, x = cast[len(cast) // 2]
                positions = []
                for idx in hits[i]:
                    tri = faces[idx]
                    weights = layer_weights(screen[tri, :2], np.array([[x, y]]))[0]
                    require(weights.min() > 1.0e-7, "Point not inside both triangles")
                    positions.append(weights @ xyz[tri])
                gap = float(np.linalg.norm(positions[0] - positions[1]))
                require(gap <= 0.00051, "Invalid intersection witness")
                records[key] = dict(
                    models=[a, b],
                    display_faces=local[i, :2].astype(int).tolist(),
                    point=positions[0].tolist(),
                    distance_m=gap,
                    azimuth=float(az),
                    elevation=float(el),
                    resolution=res,
                    pixel=[int(x), int(y)],
                    flags=int(match[4][y, x]),
                )
            if set(records) == wanted:
                return list(records.values())
    raise ValueError("No visible pixel for " + str(wanted - set(records)))


def generate(home):
    root = home / "Chicago"
    src = root / "assemblies.json"
    book = parse(src.read_bytes())
    require(sha((root / "build.json").read_bytes()) == book["build_sha256"], "Different geometry")
    db = parse((root / "build.json").read_bytes())["families"]
    plan = parse(PLAN.read_bytes())
    finding = {}
    for label, layer in plan["layers"].items():
        key, _, suffix = label.partition("_LOD")
        level = "_LOD" + suffix if suffix else ""
        group = book["groups"][key]
        require(
            group["sha256"] == layer["scene"]
            and {k: db[k]["meshes"][k + level]["output_sha256"] for k in group["members"]}
            == layer["neighbors"],
            "Stale placement or member",
        )
        items, colors, bodies = assemble(group, db, home / "Ready" / "Chicago", level)
        maps = maps_for(colors, bodies)
        wanted = {
            "+".join(sorted((k, name)))
            for k, c in layer["cuts"].items()
            for _, neighbors in c["operations"]
            for name, j in neighbors
        }
        results = find_points(bodies, maps, wanted)
        print(label, len(results), flush=True)
        finding[label] = results
        del items, colors, bodies, maps
    data = dict(assembly_sha256=sha(src.read_bytes()), plan_sha256=sha(PLAN.read_bytes()), points=finding)
    write_once(root / "joint-points.json", (json.dumps(data, indent=2, sort_keys=True) + "\n").encode())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("home", type=Path)
    generate(**vars(cli.parse_args()))
