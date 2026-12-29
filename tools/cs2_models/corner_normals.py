"""Correct only reviewed shading normals, without rewinding or welding the mesh."""

from functools import lru_cache
import numpy as np

from geometry import read_mesh
from pack import require, sha
from static_fbx import parse_fbx, encode_fbx
from surfaces import attribute, normal, streams, corner_basis
from tangent_frames import VECTORS, channels

LIBRARY = "NA_ColumbiaLowLibrary_13x10_LOD2"


def directions(points):
    return normal(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])).repeat(3, axis=0)


def alignment(points, values):
    return (directions(points) * normal(values)).sum(axis=1)


def flip_component(faces, shading):
    """Reflect only a negative normal component across the local tangent plane."""
    dot = (faces * shading).sum(axis=1)
    bad = dot < 0
    result = shading.copy()
    result[bad] -= 2 * dot[bad, None] * faces[bad]
    return result, bad


def clearance(faces, values):
    """Retain azimuth while allowing for up to one degree of importer drift."""
    minimum = 0.02  # sin(1 degree) plus a small rounding allowance
    component = (faces * normal(values)).sum(1)
    grazing = component < minimum
    output = values.copy()
    if grazing.any():
        n = normal(values[grazing])
        f = faces[grazing]
        tangent = normal(n - (f * n).sum(1, keepdims=True) * f)
        output[grazing] = np.sqrt(1 - minimum**2) * tangent + minimum * f
    return output, grazing


def library(points, source, face):
    # These source indices are locked to the incoming registered mesh hash.
    # Restore hard planes together so the other half of a quad cannot shade
    # differently. Leave the drum, dome and eight later roof cuts alone.
    require(len(points) == 500, "Library tiers changed")
    shell = np.zeros(len(points), bool)
    shell[:96] = shell[200:294] = True
    shell[[12, 16, 20, 24, 212, 216, 220, 224]] = False
    heights = points[:, :, 2]
    shafts = (
        (abs(heights.min(1) - 6.06) < 0.0001)
        & (abs(heights.max(1) - 16.8) < 0.0001)
        & (points[:, :, 1].max(1) < -18)
    )
    require(
        shafts.sum() == 88 and shell[shafts].all() and heights[shell].max() < 23.701,
        "Library portico changed",
    )
    # The ten incomplete tapered hexagons share a 3.5 m pitch. A normal
    # estimated by averaging adjacent triangles would bias the missing sides.
    v = points[shafts].reshape(-1, 3)
    column = np.rint((v[:, 0] + 15.75) / 3.5)
    radial = v[:, :2] - np.column_stack((column * 3.5 - 15.75, np.full(len(v), -19.45)))
    taper = (0.60 - 0.54) / (16.8 - 6.06)
    require(
        np.array_equal(np.unique(column), np.arange(10))
        and np.allclose(
            np.linalg.norm(radial, axis=1), 0.60 - (v[:, 2] - 6.06) * taper, rtol=0, atol=0.00002
        ),
        "Column profile changed",
    )
    output = source.copy()
    output[shell.repeat(3)] = face[shell.repeat(3)]
    shaft_mask = shafts.repeat(3)
    output[shaft_mask] = normal(np.column_stack((normal(radial), np.full(len(v), taper))))
    require(np.all((output[shaft_mask] * face[shaft_mask]).sum(1) > 0.86), "Inward library shaft")
    change = np.linalg.norm(output - source, axis=1) > 1e-6
    output[~change] = source[~change]
    return output, change


def rebuild(raw, stem):
    doc, version = parse_fbx(raw)
    require(version == 7500, "Unexpected format")
    geo = doc.one("Objects").one("Geometry")
    vertices, tri = streams(geo)
    points = vertices[tri]
    face = directions(points)
    layer = geo.one("LayerElementNormal")
    require(
        layer.one("MappingInformationType").get() == "ByPolygonVertex"
        and layer.one("ReferenceInformationType").get() == "IndexToDirect"
        and not layer.all("NormalsW"),
        "Unexpected normal layout",
    )
    source = attribute(geo, "Normal", "Normals", 3)
    out, bad = flip_component(face, source)
    require(bad.any(), "No negative corners")
    changed = bad
    if stem == LIBRARY:
        out, changed = library(points, source, face)
    out, grazing = clearance(face, out)
    changed = changed | grazing
    require(changed[bad].all() and np.array_equal(out[~changed], source[~changed]), "Bad normal selection")
    data, index = np.unique(out, axis=0, return_inverse=True)
    layer.one("Normals").put(data)
    layer.one("NormalsIndex").put(index)
    pair = channels(geo)
    if pair is not None:
        uv = attribute(geo, "UV", "UV", 2).reshape(-1, 3, 2)
        ids = np.flatnonzero(changed.reshape(-1, 3).any(1))
        active = changed.reshape(-1, 3)[ids].reshape(-1)
        n = normal(out[ids[:, None] * 3 + np.arange(3)].reshape(-1, 3))
        # Guard unedited corners on the same triangle against degenerate
        # derivatives. Only changed vectors are ever written back.
        n[~active] = directions(points[ids])[~active]
        basis = corner_basis(points[ids], uv[ids], n)
        frame = np.stack([basis[0][active], basis[1][active], n[active]], axis=1)
        require(
            np.allclose(frame @ frame.transpose(0, 2, 1), np.eye(3), rtol=0, atol=1e-7),
            "Invalid tangent repair",
        )
        for tag, prior, updated in zip(VECTORS, pair, basis, strict=True):
            t = geo.one("LayerElement" + tag)
            require(
                t.one("ReferenceInformationType").get() == "Direct"
                and t.one("MappingInformationType").get() == "ByPolygonVertex",
                "Tangent layout",
            )
            total = prior.copy()
            total[changed] = updated[active]
            t.one(tag + "s").put(total)
    blob = encode_fbx(doc)
    reread = parse_fbx(blob)[0].one("Objects").one("Geometry")
    first = read_mesh(raw)
    last = read_mesh(blob)
    original = alignment(first.position[first.indices[first.triangles()]], first.normal)
    new = alignment(last.position[last.indices[last.triangles()]], last.normal)
    require(
        np.array_equal(original < 0, bad)
        and (new > 0).all()
        and np.array_equal(attribute(reread, "Normal", "Normals", 3), out)
        and np.array_equal(last.normal[~changed], first.normal[~changed])
        and first.info == last.info
        and all(
            np.array_equal(getattr(first, k), getattr(last, k))
            for k in ("position", "indices", "sizes", "uv")
        ),
        "Corner rewrite drift",
    )
    if pair is not None:
        for prior, saved, updated in zip(pair, channels(reread), basis, strict=True):
            require(
                np.array_equal(prior[~changed], saved[~changed])
                and np.array_equal(saved[changed], updated[active]),
                "Tangent rewrite drift",
            )
    return blob, dict(
        before=sha(raw),
        after=sha(blob),
        negative=int(bad.sum()),
        corners=int(changed.sum()),
        faces=int(changed.reshape(-1, 3).any(1).sum()),
        tangent=pair is not None,
        reserve=int((grazing & ~bad).sum()),
    )


@lru_cache(maxsize=1)
def recipes():
    from normal_table import recipes as published

    return {stem: {k: v for k, v in spec.items() if k != "finished"} for stem, spec in published().items()}


def apply(streams, records, asset):
    for level in ("", "_LOD1", "_LOD2"):
        stem = asset + level
        plan = recipes().get(stem)
        if plan is None:
            continue
        entry = records[stem]
        raw = streams[stem]
        require(entry["output_sha256"] == sha(raw) == plan["before"], "Wrong corner input " + stem)
        out, action = rebuild(raw, stem)
        require(action == plan, "Corner recipe changed " + stem)
        streams[stem] = out
        entry["after"]["digest"] = read_mesh(out).fingerprint()
        entry["details"]["corner_normals"] = action
        entry["changes"].append("align_corner_normals")
        entry["output_sha256"] = action["after"]


def validate(build):
    for item in build["families"].values():
        for stem, row in item["meshes"].items():
            note = row["details"].get("corner_normals")
            count = row["changes"].count("align_corner_normals")
            plan = recipes().get(stem)
            if plan is None:
                require(not count and note is None, "Unregistered corner update " + stem)
                continue
            surface = row["details"].get("surface_finish")
            last = surface["intermediate_sha256"] if surface else row["output_sha256"]
            require(
                count == 1
                and note == plan
                and note["before"] != last == note["after"]
                and 0 < note["negative"] <= note["corners"] <= 3 * note["faces"]
                and note["faces"] <= note["corners"],
                "Wrong corner record " + stem,
            )
