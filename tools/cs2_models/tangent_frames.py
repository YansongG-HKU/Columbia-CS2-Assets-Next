"""Restore missing tangent pairs on pinned FBX bodies before surface partitioning."""

from functools import lru_cache
from pathlib import Path
import numpy as np

from geometry import read_mesh
from pack import parse, require, sha
from static_fbx import parse_fbx, encode_fbx
from surfaces import attribute, corner_basis, normal, streams

VECTORS = ("Tangent", "Binormal")
MINIMUM = 1.0e-6


def channels(geometry):
    layers = [geometry.all("LayerElement" + tag) for tag in VECTORS]
    if not any(layers):
        return None
    require(all(len(x) == 1 for x in layers), "Incomplete tangent layer pair")
    values = [attribute(geometry, tag, tag + "s", 3) for tag in VECTORS]
    require(all(np.isfinite(x).all() for x in values), "Nonfinite tangent")
    return values


def missing(values):
    first, second = [np.linalg.norm(x, axis=1) < MINIMUM for x in values]
    require(np.array_equal(first, second), "Unpaired missing directions")
    return first


def corrected(points, uv, normals, values):
    """Use the derivative of position along +U with the authored corner normal."""
    bad = missing(values)
    require(bad.any() and all((v[bad] == 0).all() for v in values), "Expected missing tangent pair")
    ids = np.unique(np.flatnonzero(bad) // 3)
    q = points[ids]
    chart = uv.reshape(-1, 3, 2)[ids]
    mask = bad.reshape(-1, 3)[ids].reshape(-1)
    axis = normal(normals.reshape(-1, 3, 3)[ids].reshape(-1, 3))
    pair = corner_basis(q, chart, axis)
    # Recheck the recovered local frame and never re-average the good corners.
    basis = np.stack([pair[0][mask], pair[1][mask], axis[mask]], axis=1)
    require(
        np.allclose(basis @ basis.transpose(0, 2, 1), np.eye(3), rtol=0, atol=1.0e-7),
        "Invalid local tangent basis",
    )
    out = [v.copy() for v in values]
    for target, part in zip(out, pair, strict=True):
        target[bad] = part[mask]
    return out, bad


def rebuild(raw):
    doc, version = parse_fbx(raw)
    require(version == 7500, "Unexpected static export")
    geo = doc.one("Objects").one("Geometry")
    vertices, tri = streams(geo)
    original = channels(geo)
    require(original is not None, "No tangent data to correct")
    changed, bad = corrected(
        vertices[tri], attribute(geo, "UV", "UV", 2), attribute(geo, "Normal", "Normals", 3), original
    )
    for tag, source, target in zip(VECTORS, original, changed, strict=True):
        layer = geo.one("LayerElement" + tag)
        require(
            layer.one("MappingInformationType").get() == "ByPolygonVertex"
            and layer.one("ReferenceInformationType").get() == "Direct",
            "Expected direct corner layers",
        )
        require(np.array_equal(source[~bad], target[~bad]), "Valid corners changed")
        layer.one(tag + "s").put(target)
    blob = encode_fbx(doc)
    check = parse_fbx(blob)[0].one("Objects").one("Geometry")
    saved = channels(check)
    require(
        not missing(saved).any() and all(np.array_equal(x, y) for x, y in zip(saved, changed, strict=True)),
        "Tangent rewrite mismatch",
    )
    require(read_mesh(raw).fingerprint() == read_mesh(blob).fingerprint(), "Geometry, UV or normal changed")
    return blob, dict(
        before=sha(raw), after=sha(blob), corners=int(bad.sum()), faces=int(bad.reshape(-1, 3).any(1).sum())
    )


@lru_cache(maxsize=1)
def recipes():
    return parse(Path(__file__).with_name("tangent-frames.json").read_bytes())


def apply(streams, records, asset):
    for level in ("", "_LOD1", "_LOD2"):
        stem = asset + level
        plan = recipes().get(stem)
        if plan is None:
            continue
        record = records[stem]
        raw = streams[stem]
        require(sha(raw) == record["output_sha256"] == plan["before"], "Unrecognized tangent input " + stem)
        blob, action = rebuild(raw)
        require(plan == action, "Tangent correction drift " + stem)
        streams[stem] = blob
        record["changes"].append("restore_tangent_pairs")
        record["details"]["tangent_frames"] = action
        record["output_sha256"] = plan["after"]


def validate(build):
    """Confirm only the listed corrections occurred, in front of any surface cut."""
    expected = recipes()
    found = set()
    for item in build["families"].values():
        for stem, row in item["meshes"].items():
            note = row["details"].get("tangent_frames")
            count = row["changes"].count("restore_tangent_pairs")
            if stem not in expected:
                require(not count and note is None, "Unregistered frame edit " + stem)
                continue
            require(
                stem not in found and count == 1 and note == expected[stem],
                "Tangent manifest mismatch " + stem,
            )
            surface = row["details"].get("surface_finish")
            downstream = surface["intermediate_sha256"] if surface else row["output_sha256"]
            corrected = row["details"].get("corner_normals")
            if corrected:
                downstream = corrected["before"]
            require(
                note["after"] == downstream
                and note["before"] != downstream
                and 0 < note["faces"] <= note["corners"] <= 3 * note["faces"],
                "Tangent lineage changed " + stem,
            )
            found.add(stem)
    return found
