"""Rebuild selected bridge tiers at their exact original per-part cost.

The pinned runs select pairs of coplanar source triangles. The 6 planting beds
use closed fitted meshes and the foliage swatch. Selection and fitting are
offline authoring steps, independent of the projection tests below.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from assessment import silhouette
from geometry import measure, read_mesh
from pack import parse, require, sha
from railings import expand, layers, sheets, usage, protected, chart_group
from retopology import verify_corners, replace, exterior
from static_fbx import parse_fbx, encode_fbx, normalize
from surfaces import retain, topology, normal, corner_basis, direct
from textures import ROLES

UNCHANGED = {"NA_GlassGallery_24m", "NA_SplitLevel_24m", "NA_BrickArcade_16m"}
INDEPENDENT = [(a, h) for a in np.arange(3.75, 360.0, 15.0) for h in (-47.0, -8.0, 3.0, 28.0, 77.0)]


@lru_cache(maxsize=1)
def recipes():
    data = parse(Path(__file__).with_name("bridge-shapes.json").read_bytes())
    require(len(data) == 14, "Expected eight bridges and six beds")
    return data


def foliage(geo, mesh, plan):
    xyz = np.asarray(plan["vertices"], float)
    tri = np.asarray(plan["triangles"], np.int32)
    require(
        len(xyz) == len(tri) // 2 + 2 and np.array_equal(np.unique(tri), np.arange(len(xyz))),
        "Planting bed connectivity",
    )
    for field in ("min_m", "max_m"):
        actual = xyz.min(0) if field == "min_m" else xyz.max(0)
        require(np.allclose(actual, mesh.info[field], atol=0.000001, rtol=0), field)
    local = (xyz - mesh.info["pivot_m"]) @ np.linalg.inv(mesh.info["world_linear"])
    topology(geo, local, tri)
    p = local[tri]
    flat = normal(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]))
    # Angle weighting avoids lighting seams at triangulated end caps.
    weight = np.zeros_like(local)
    for i in range(3):
        a = normal(p[:, (i + 1) % 3] - p[:, i])
        b = normal(p[:, (i + 2) % 3] - p[:, i])
        angle = np.arccos(np.clip((a * b).sum(1), -1, 1))
        np.add.at(weight, tri[:, i], flat * angle[:, None])
    smooth = normal(weight)[tri.ravel()]
    face = flat.repeat(3, axis=0)
    tilt = (smooth * face).sum(1, keepdims=True)
    norms = normal(smooth + face * np.maximum(0.2 - tilt, 0.0))
    uv = np.tile(mesh.uv[:3], (len(tri), 1, 1))
    require(
        np.allclose(uv[0].min(0), [0.82, 0.64]) and np.allclose(uv[0].max(0), [0.93, 0.86]),
        "Different foliage material",
    )
    t, b = corner_basis(p, uv, norms)
    for key, name, values in (
        ("Normal", "Normals", norms),
        ("UV", "UV", uv),
        ("Tangent", "Tangents", t),
        ("Binormal", "Binormals", b),
    ):
        direct(geo, key, name, values)
    return dict(method="fitted_foliage", topology="closed", vertices=len(xyz))


def bridge(geo, mesh, stem, plan):
    bounds = np.asarray(plan["runs"], int)
    require(
        bounds.size
        and not bounds.size % 2
        and bounds[0] >= 0
        and bounds[-1] <= len(mesh.sizes)
        and np.all(np.diff(bounds) > 0),
        "Invalid bridge selection",
    )
    keep = np.zeros(len(mesh.sizes), bool)
    for a, b in bounds.reshape(-1, 2):
        keep[a:b] = True
    result = dict(method="bridge_surfaces", retained=int(keep.sum()), additional=0)
    if not layers(stem):
        retain(geo, keep)
    else:
        posts, sides, faces, tex, charts = sheets(mesh, stem)
        require(usage(stem) == charts and not (posts & keep & ~sides).any(), "Invalid post selection")
        require(protected(mesh.uv, chart_group(stem[:-5])), "Source UV in reserved area")
        replace(geo, mesh, keep, faces, tex)
        result.update(
            additional=len(faces),
            mapped_posts=int(posts.sum()) // 12,
            side_triangles=int((keep & sides).sum()),
            sheet_count=int(sum(charts.values())),
        )
    return keep, result


def compare(base, old, shown, shrub):
    result = {}
    for key, mesh in (("original", old), ("revised", shown)):
        result[key] = silhouette([base], [mesh])
    for metric in ("min_iou", "mean_iou"):
        require(result["revised"][metric] > result["original"][metric], "No silhouette gain " + str(result))
    check = exterior(base, shown, [], INDEPENDENT, res=315)
    result["off_axis"] = check
    require(check["min_iou"] > (0.79 if shrub else 0.90), "Oblique silhouette " + str(check))
    return result


def rebuild(asset, stem, raw, source, binary, record, maps):
    if asset in UNCHANGED:
        return binary, record
    group = recipes()[asset]
    plan = group[stem[-5:]]
    require(
        source["input_sha256"] == group["source"] and record["input_sha256"] == plan["source"],
        "Bridge recipe input mismatch " + stem,
    )
    require(
        sha(raw) == source["output_sha256"] and source["before"]["digest"] == source["after"]["digest"],
        "Bridge main changed",
    )
    doc, _ = parse_fbx(raw)
    normalize(doc, stem)
    geo = doc.one("Objects").one("Geometry")
    mesh = read_mesh(raw)
    shrub = asset.startswith("NA_GardenShrubBed_")
    if shrub:
        details = foliage(geo, mesh, plan)
    else:
        keep, details = bridge(geo, mesh, stem, plan)
    out = encode_fbx(doc)
    candidate = read_mesh(out)
    after = measure(candidate, stem)
    if shrub:
        shape = after["topology"]
        require(
            all(shape[k] == 0 for k in ("boundary_edges", "overconnected_edges", "orientation_conflicts"))
            and after["opposing_pairs"] == 0,
            "Planting bed must be closed",
        )
    else:
        verify_corners(mesh, candidate, keep)
    require(
        not after["flags"]
        and not record["review"]
        and after["triangles"] == record["before"]["triangles"]
        and all(after[k] == record["before"][k] for k in ("pivot_m", "world_linear", "axes")),
        "Bridge budget, transform or geometry " + stem + " " + str(after["flags"]),
    )
    shown = candidate
    if layers(stem):
        with Image.open(maps["BaseColor"]) as image:
            shown = expand(candidate, image, usage(stem))
    details["main_sha256"] = source["input_sha256"]
    details["projection"] = compare(mesh, read_mesh(binary), shown, shrub)
    record["changes"].append(details["method"])
    record["details"]["bridge_rebuild"] = details
    record.update(output_sha256=sha(out), after=after)
    return out, record


def check_materials(main, asset, info, dest):
    """Check that a face borrowed from Main still samples the same material family."""
    uv = main.uv.reshape(-1, 3, 2)
    samples = np.vstack([main.uv, uv.mean(1), ((uv + np.roll(uv, 1, axis=1)) * 0.5).reshape(-1, 2)])
    limits = {"BaseColor": 6, "ControlMask": 0, "MaskMap": 2, "Normal": 22, "Emissive": 0}
    errors = {}
    for role in ROLES:
        pixels = []
        for suffix in ("", "_LOD2"):
            path = info["textures"][asset + suffix + "_" + role + ".png"]["path"]
            with Image.open(dest / path) as im:
                data = np.asarray(im.convert("RGBA"))
                x, y = (samples * np.array([1.0, -1.0]) + [0.0, 1.0]).T
                i, j = (np.clip(q * im.width, 0, im.width - 1).astype(int) for q in (x, y))
                pixels.append(data[j, i].astype(int))
        maximum = int(np.abs(pixels[0] - pixels[1]).max())
        require(maximum <= limits[role], asset + " far swatch changed " + role)
        errors[role] = maximum
    return dict(uv_samples=len(samples), max_delta=errors)
