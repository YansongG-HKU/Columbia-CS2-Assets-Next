"""Use the primary FBX's unit and object basis for an entire static family.

Equivalent world coordinates are insufficient if a submesh importer strips
node transforms. Only accept the authored Blender profiles and rigid rotations.
Nothing in this pass changes the primary file, winding, UVs or physical scale.
"""

from copy import deepcopy
import numpy as np

from geometry import measure, read_mesh
from pack import require, sha
from static_fbx import parse_fbx, encode_fbx


BASIS = ("axes", "meters_per_unit", "world_linear", "pivot_m")
UNITS = {"UnitScaleFactor", "OriginalUnitScaleFactor"}
LOCAL = {"Lcl Rotation", "Lcl Scaling"}


def equal(first, second):
    return all(first[k] == second[k] for k in BASIS)


def check_basis(info):
    transform = np.asarray(info["world_linear"], dtype=float)
    require(
        info["meters_per_unit"] in (0.01, 1.0) and info["axes"] == [0, 2, 4] and not any(info["pivot_m"]),
        "Unsupported FBX axes, units or pivot",
    )
    require(
        np.max(np.abs(transform @ transform.T - np.eye(3))) < 1.0e-12
        and abs(np.linalg.det(transform) - 1) < 1.0e-12,
        "Non-rigid FBX transform",
    )
    return transform


def copy_properties(source, dest, keys):
    def take(p):
        return p.name == "P" and p.get() in keys

    nodes = [n for n in source.children if take(n)]
    require(len({n.get() for n in nodes}) == len(nodes), "Duplicate FBX transform metadata")
    if keys == UNITS:
        require(len(nodes) == 2, "Missing FBX unit metadata")
    dest.children = deepcopy(nodes) + [n for n in dest.children if not take(n)]


def channels(doc):
    model = doc.one("Objects").one("Model").one("Properties70")
    for prop in model.all("P"):
        name = prop.get()
        if name.startswith(
            (
                "Lcl ",
                "PreRotation",
                "PostRotation",
                "Geometric",
                "RotationPivot",
                "ScalingPivot",
                "RotationOffset",
                "ScalingOffset",
            )
        ):
            require(name in LOCAL, "Nontrivial node transform " + name)
    return doc.one("GlobalSettings").one("Properties70"), model


def rotate(geometry, relative):
    changed = []
    for c in geometry.children:
        require(
            c.name
            in {
                "Properties70",
                "GeometryVersion",
                "Vertices",
                "PolygonVertexIndex",
                "Edges",
                "LayerElementSmoothing",
                "LayerElementNormal",
                "LayerElementTangent",
                "LayerElementBinormal",
                "LayerElementUV",
                "LayerElementMaterial",
                "Layer",
            },
            "Unsupported coordinate stream " + c.name,
        )
    for node in geometry.walk():
        if node.name in ("Vertices", "Normals", "Tangents", "Binormals"):
            require(node.raw[0][:1] == b"d", "Expected double precision FBX vectors")
            raw = node.array().reshape(-1, 3)
            values = raw @ relative
            require(np.isfinite(values).all(), "Non-finite FBX vector")
            node.put(values)
            changed.append(node.name)
    require(changed.count("Vertices") == changed.count("Normals") == 1, "Ambiguous vector layer")
    return changed


def align(raw, name, record, parent, parent_record):
    after = record["after"]
    target = parent_record["after"]
    require(
        sha(raw) == record["output_sha256"] and sha(parent) == parent_record["output_sha256"],
        "Different intermediate FBX " + name,
    )
    if equal(after, target):
        return raw
    old = read_mesh(raw)
    first, last = check_basis(after), check_basis(target)
    require(equal(old.info, after), "Stale child basis " + name)
    doc, v = parse_fbx(raw)
    xyz = doc.one("Objects").one("Geometry").one("Vertices")
    coords = xyz.raw[0]
    primary, pv = parse_fbx(parent)
    require(v == pv == 7500, "Align the staged 7500 files only")
    a, b = channels(primary)
    c, d = channels(doc)
    copy_properties(a, c, UNITS)
    copy_properties(b, d, LOCAL)
    # Row-vector matrices. Omit multiplication for changes to the FBX unit
    # encoding alone, to retain byte-identical coordinate arrays.
    rotated = []
    if np.max(np.abs(first - last)) > 1.0e-14:
        rotated = rotate(doc.one("Objects").one("Geometry"), first @ last.T)
    out = encode_fbx(doc)
    final = read_mesh(out)
    require(equal(final.info, target), "Child FBX does not match master basis " + name)
    require(
        all(
            np.array_equal(getattr(old, field), getattr(final, field)) for field in ("indices", "uv", "sizes")
        ),
        "Corner order or UV drift " + name,
    )
    position = float(np.max(np.abs(old.position - final.position)))
    normal = float(np.max(np.abs(old.normal - final.normal)))
    require(position < 1.0e-9 and normal < 1.0e-10, "Reorientation moved the mesh " + name)
    profile = measure(final, name)
    extra = {}
    if not rotated:
        require(xyz.raw[0] == coords, "Unit change altered local vertex data")
    if after["topology"] != profile["topology"]:
        # Exact world equality can depend on where the unit multiplication
        # rounded. Do not weld control points, adjust an epsilon, or accept
        # a reordered index stream. Only identical binary vertex arrays and
        # identical per-vertex float32 world positions qualify.
        require(
            not rotated
            and np.array_equal(old.position.astype(np.float32), final.position.astype(np.float32)),
            "Different surface connectivity " + name,
        )
        extra = dict(
            before_exact_position_edges=after["topology"],
            local_vertex_bytes_identical=True,
            fp32_positions_identical=True,
        )
    for field in (
        "triangles",
        "vertices",
        "polygons",
        "materials",
        "mesh",
        "object",
        "flags",
        "degenerate",
        "duplicate",
        "opposing_pairs",
        "zero_uv",
        "reversed_normals",
        "room_crossings",
    ):
        require(after.get(field) == profile.get(field), "Different " + field + " after reorientation " + name)
    record["details"]["basis"] = dict(
        intermediate_sha256=sha(raw),
        source_meters_per_unit=after["meters_per_unit"],
        source_world_linear=after["world_linear"],
        reference_sha256=sha(parent),
        rotated=rotated,
        max_position_delta_m=position,
        max_normal_delta=normal,
        **extra,
    )
    record["changes"].append("align_fbx_basis")
    record.update(output_sha256=sha(out), after=profile)
    return out


def family(streams, records, asset):
    target = records[asset]
    check_basis(target["after"])
    require(set(streams) == set(records), "Missing family stream")
    for name, record in records.items():
        if name != asset:
            streams[name] = align(streams[name], name, record, streams[asset], target)
