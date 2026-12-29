"""Check actual FBX arrays under single-precision import and report a UV16 sensitivity study.

The half-precision test is deliberately advisory. It does not assume an importer
uses FP16, nor does it change any stored UVs.
"""

import argparse
from pathlib import Path

import numpy as np

from geometry import area_uv
from pack import check_name, parse, require, sha
from static_fbx import parse_fbx
from surfaces import attribute, streams
from tangent_frames import channels, missing, validate


from precision_table import COLUMNS, METRICS, passed


def position_profile(points, world):
    """Round *local* file coordinates to float32 before applying the unchanged object basis."""
    require(np.isfinite(points).all() and np.isfinite(world).all(), "Non-finite input")

    def edges(q):
        delta = (q - np.roll(q, 1, axis=1)) @ world
        require(np.isfinite(delta).all(), "Coordinate overflow")
        return delta, np.cross(delta[:, 1], delta[:, 2])

    delta, n = edges(points)
    lengths = np.linalg.norm(delta, axis=2)
    area = np.linalg.norm(n, axis=1)
    require((area > 0).all(), "Degenerate source triangle")
    shortest = lengths.min(axis=1)
    altitude = area / lengths.max(axis=1)
    _, norm = edges(points.astype(np.float32).astype(float))
    return dict(
        shortest_edge_um=round(float(shortest.min()) * 1e6, 6),
        minimum_altitude_um=round(float(altitude.min()) * 1e6, 6),
        micro_triangles=int(((shortest < 12e-6) & (area < 1e-4)).sum()),
        collapsed_position32=int((np.linalg.norm(norm, axis=1) <= 2.0e-12).sum()),
        inverted_position32=int((np.sum(n * norm, axis=1) < 0).sum()),
    )


def uv_profile(uv):
    initial = area_uv(uv)
    require(np.isfinite(uv).all() and (np.abs(initial) > 0).all(), "Invalid source UV")

    def risk(precision):
        measured = area_uv(uv.astype(precision).astype(float))
        require(np.isfinite(measured).all(), "UV outside diagnostic range")
        return int((np.abs(measured) <= 1.0e-14).sum()), int((measured * initial < 0).sum())

    a, b = risk(np.float32)
    c, d = risk(np.float16)
    return dict(
        collapsed_uv32=a, inverted_uv32=b, hypothetical_collapsed_uv16=c, hypothetical_inverted_uv16=d
    )


def smoothing(geo, triangles):
    layers = geo.all("LayerElementSmoothing")
    for layer in layers:
        mapping = layer.one("MappingInformationType").get()
        count = {
            "ByEdge": geo.one("Edges").array().size if geo.all("Edges") else -1,
            "ByPolygon": triangles,
            "AllSame": 1,
        }.get(mapping)
        require(count == layer.one("Smoothing").array().size, "Smoothing count mismatch")
    return len(layers)


def facing(points, normals):
    """Corner checks must also pass after rounding the FBX arrays to float32."""
    from corner_normals import alignment

    a = alignment(points, normals)
    b = alignment(points.astype(np.float32).astype(float), normals.astype(np.float32).astype(float))
    require(
        (a > np.sin(np.pi / 180)).all() and (b > np.sin(np.pi / 180)).all(),
        "Insufficient corner normal clearance",
    )
    return float(a.min()), float(b.min())


def inspect(raw, info, restored=0):
    geo = parse_fbx(raw)[0].one("Objects").one("Geometry")
    vertices, faces = streams(geo)
    result = position_profile(vertices[faces], np.asarray(info["world_linear"]))
    result.update(uv_profile(attribute(geo, "UV", "UV", 2).reshape(-1, 3, 2)))
    normals = attribute(geo, "Normal", "Normals", 3)
    original_min, rounded_min = facing(vertices[faces], normals)
    result.update(minimum_dot=original_min, minimum_dot32=rounded_min)
    error = np.abs(np.linalg.norm(normals, axis=1) - 1.0)
    require(np.isfinite(error).all(), "Nonfinite normals")
    pair = channels(geo)
    count = 0 if pair is None else len(pair[0])
    require(0 <= restored <= count, "Repair count exceeds channel")
    result.update(
        triangles=len(faces),
        smoothing_layers=smoothing(geo, len(faces)),
        bad_normals=int((error > 1.0e-4).sum()),
        max_normal_length_error=round(float(error.max()), 9),
        tangent_corners=count,
        restored_corners=restored,
        missing_tangent_pairs=0 if pair is None else int(missing(pair).sum()),
    )
    passed(result)
    return result


def report(home, p, orientations=None):
    from scope import validate_scope
    from surface_edits import validate as finishes

    require(p in {"Chicago", "Penn", "Columbia", "Next", "Skybridge"}, "Unsupported project")
    folder = home / p
    build = parse((folder / "build.json").read_bytes())
    require(build["project"] == p, "Mismatched report")
    validate_scope(folder, build)
    validate(build)
    finishes(build)
    from corner_normals import validate as corners

    corners(build)
    digests = parse((folder / "output_sha256.json").read_bytes())
    rows = []

    if orientations is not None:
        from normal_table import counts
        from model_report import readback

        checked = readback(folder, build, digests)

    def add(group, path, blob, h, record, restored=0, joint=None):
        require(sha(blob) == h, "Stale mesh " + path)
        result = inspect(blob, record["after"], restored)
        if orientations is not None:
            test = joint if group else checked[path]
            require(
                test["triangles"] == result["triangles"] and test["min_corner_face_cos"] > 0,
                "Incomplete Blender orientation " + path,
            )
            note = None if group else record["details"].get("corner_normals")
            orientations.append(
                [
                    p,
                    group,
                    path,
                    h,
                    3 * result["triangles"],
                    result["minimum_dot"],
                    result["minimum_dot32"],
                    test["min_corner_face_cos"],
                    *counts(note),
                ]
            )
        rows.append([p, group, path, h, *[result[field] for field in METRICS]])

    for family in build["families"].values():
        for stem, r in family["meshes"].items():
            path = check_name(family["directory"] + "/" + stem + ".fbx")
            require(digests[path] == r["output_sha256"], "File list drift " + path)
            restored = r["details"].get("tangent_frames", {}).get("corners", 0)
            add("", path, (home / "Ready" / p / path).read_bytes(), digests[path], r, restored)
    require(len(rows) == sum(k.endswith(".fbx") for k in digests), "Missing FBX")
    if p == "Chicago":
        from assembly_export import reviewed

        for group, item in reviewed(folder)["groups"].items():
            for tier in item["layers"].values():
                for name, e in tier["edits"].items():
                    path = check_name(e["path"])
                    actual = folder / "joint-options" / check_name(group) / path
                    r = build["families"][name]["meshes"][e["stem"]]
                    require(e["before"] == r["output_sha256"], "Wrong parent")
                    add(group, path, actual.read_bytes(), e["after"], r, joint=e["readback"])
    print(
        "Precision",
        p,
        len(rows),
        "FBX",
        sum(row[COLUMNS.index("restored_corners")] for row in rows),
        "restored corners",
        flush=True,
    )
    return rows


if __name__ == "__main__":
    from model_report import csv_file

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    parser.add_argument("projects", nargs="+")
    args = parser.parse_args()
    require(len(set(args.projects)) == len(args.projects), "Duplicate project")
    from normal_table import COLUMNS as orientation_header

    orientations = []
    records = [row for project in args.projects for row in report(args.home, project, orientations)]
    csv_file(args.home / "normals.csv", [orientation_header, *orientations])
    csv_file(args.home / "precision.csv", [COLUMNS, *records])
