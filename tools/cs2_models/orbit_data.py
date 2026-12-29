"""Build self-contained inspection geometry from native FBX corner streams.

FBX remains authoritative. A glTF scene holds a single tier, in the same
Y-up metre coordinates. Shared positions on UV seams or hard edges are
split without averaging. BaseColor is the only game texture being displayed.
"""

from base64 import b64encode
import gzip
import json
import struct

import numpy as np
from trimesh import Scene, Trimesh
from trimesh.exchange.gltf import export_glb
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from geometry import read_mesh
from pack import parse, require, sha
from pipeline import tier
from preview import COLORS, original


from textures import write_once


def corners(mesh, kind):
    tri = mesh.triangles()
    p = mesh.position[mesh.indices[tri]]
    normals = mesh.normal[tri].copy()
    norm = np.linalg.norm(normals, axis=2)
    invalid = norm < 1.0e-8
    if invalid.any():
        face = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        normals[invalid] = face[np.where(invalid)[0]]
    lengths = np.linalg.norm(normals, axis=2, keepdims=True)
    require(np.all(lengths > 0) and np.isfinite(lengths).all(), "Unrenderable normals")
    normals /= lengths
    uv = mesh.uv[tri]
    data = np.column_stack((p.reshape(-1, 3), normals.reshape(-1, 3), uv.reshape(-1, 2))).astype("<f4")
    require(np.isfinite(data).all(), kind)
    return data, int(invalid.sum())


def compact(data):
    # Compare complete float32 records by bytes. Keep original triangle order.
    keys = np.ascontiguousarray(data).view(np.dtype((np.void, data.strides[0]))).ravel()
    _, first, ix = np.unique(keys, return_index=True, return_inverse=True)
    return data[first], ix.reshape(-1, 3)


def stream(glb):
    """Read packed accessors independently of the mesh exporter."""
    magic, version, amount, head_len, tag = struct.unpack_from("<4sIII4s", glb)
    require((magic, version, amount, tag) == (b"glTF", 2, len(glb), b"JSON"), "Malformed GLB")
    doc = parse(glb[20 : 20 + head_len])
    n, mark = struct.unpack_from("<I4s", glb, 20 + head_len)
    data = memoryview(glb)[28 + head_len :]
    require(len(data) == n and mark == b"BIN\x00", "GLB buffer")

    def view(i):
        item = doc["bufferViews"][i]
        require(item["buffer"] == 0 and "byteStride" not in item, "Unexpected glTF layout")
        start = item.get("byteOffset", 0)
        return data[start : start + item["byteLength"]]

    def get(i):
        acc = doc["accessors"][i]
        size = {"SCALAR": 1, "VEC3": 3, "VEC2": 2}[acc["type"]]
        dtype = {5126: "<f4", 5125: "<u4", 5123: "<u2", 5121: "u1"}[acc["componentType"]]
        return np.frombuffer(
            view(acc["bufferView"]), dtype=dtype, offset=acc.get("byteOffset", 0), count=acc["count"] * size
        ).reshape(-1, size)

    return doc, get


def confirm(glb, expected, color):
    doc, accessor = stream(glb)
    require(len(doc["meshes"]) == len(expected) and len(doc["images"]) == 1, "Incomplete preview")
    require(
        doc["images"][0] == {"uri": sha(color) + ".png"} and doc["textures"] == [{"source": 0}],
        "Unexpected colour binding",
    )
    require(
        all(not {"matrix", "scale", "rotation", "translation"}.intersection(node) for node in doc["nodes"]),
        "Preview transformed",
    )
    recorded = set()
    for item in doc["meshes"]:
        src = item["extras"]["qa_mesh"]
        require(
            src not in recorded and src in expected and len(item["primitives"]) == 1, "Preview prim count"
        )
        recorded.add(src)
        prim = item["primitives"][0]
        indices = accessor(prim["indices"]).ravel()
        attributes = prim["attributes"]
        p = accessor(attributes["POSITION"])[indices]
        n = accessor(attributes["NORMAL"])[indices]
        uv = accessor(attributes["TEXCOORD_0"])[indices].copy()
        uv[:, 1] = 1.0 - uv[:, 1]
        data = expected[src]
        require(
            np.array_equal(p, data[:, :3])
            and np.max(abs(n - data[:, 3:6])) < 1.0e-6
            and np.max(abs(uv - data[:, 6:])) < 1.0e-6,
            "Preview corner mismatch " + src,
        )
        mat = doc["materials"][prim["material"]]
        colored = "baseColorTexture" in mat["pbrMetallicRoughness"]
        require(colored == (item["extras"]["qa_role"] == "Body"), "Incorrect base map binding")


def build_scene(paths, refs, texture):
    scene = Scene()
    expected = {}
    repairs = 0
    for spec in refs:
        name = spec["name"]
        kind = spec["kind"]
        raw = paths[name].read_bytes()
        require(sha(raw) == spec["sha256"], name)
        data, replaced = corners(read_mesh(raw), name)
        require(len(data) == 3 * spec["triangles"], "Triangle count changed " + name)
        repairs += replaced
        expected[name] = data
        body = kind == "Body"
        unique, index = compact(data)
        material = PBRMaterial(
            name=kind,
            metallicFactor=0.0,
            roughnessFactor=0.86,
            baseColorFactor=([255] * 4 if body else [*COLORS[kind], 255]),
            alphaMode="MASK" if body else "OPAQUE",
            alphaCutoff=0.5 if body else None,
        )
        model = Trimesh(
            vertices=unique[:, :3],
            faces=index,
            vertex_normals=unique[:, 3:6],
            visual=TextureVisuals(uv=unique[:, 6:], material=material),
            metadata={"qa_mesh": name, "qa_role": kind, "fbx_sha256": spec["sha256"]},
            process=False,
            validate=False,
        )
        scene.add_geometry(model, node_name=name, geom_name=name)

    def bind_color(tree):
        # glTF 2.0 allows a GLB with a separate PNG. The browser resolves
        # this content-addressed URI exclusively from the same HTML document.
        tree["images"] = [{"uri": sha(texture) + ".png"}]
        tree["textures"] = [{"source": 0}]
        for mat in tree["materials"]:
            if mat.get("name") == "Body":
                mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}

    glb = export_glb(scene, include_normals=True, unitize_normals=True, tree_postprocessor=bind_color)
    confirm(glb, expected, texture)
    return glb, repairs


def descriptor(info, ready, source, level):
    key = info["asset"]
    stem = key + ("_LOD" + str(level) if level else "")
    stage = "before" if source else "after"
    digest = "input_sha256" if source else "output_sha256"
    paths = {}
    refs = []
    for n, row in sorted(info["meshes"].items()):
        if tier(n) != level:
            continue
        kind = n[len(stem) :].lstrip("_") or "Body"
        require(n == stem or (n.startswith(stem + "_") and kind in COLORS), "Preview mesh group")
        paths[n] = source[0][n] if source else ready / info["directory"] / (n + ".fbx")
        refs.append(dict(name=n, kind=kind, sha256=row[digest], triangles=row[stage]["triangles"]))
    tex = info["textures"][stem + "_BaseColor.png"]
    image = (source[1][level] if source else ready / tex["path"]).read_bytes()
    if not source:
        require(sha(image) == tex["output_sha256"], "Texture drift " + stem)
    require(sum(r["kind"] == "Body" for r in refs) == 1, "Expected one body")
    return paths, refs, image


def prepare(cache, info, ready, source, level, joint=None):
    paths, refs, image = descriptor(info, ready, source, level)
    if joint:
        path, proof = joint
        body = next(r for r in refs if r["kind"] == "Body")
        require(
            source is None
            and body["name"] == proof["stem"]
            and body["sha256"] == proof["before"]
            and proof["after"] == sha(path.read_bytes())
            and proof["original"] == body["triangles"],
            "Unexpected assembly replacement",
        )
        paths[body["name"]] = path
        body.update(sha256=proof["after"], triangles=proof["triangles"])
    recipe = {"meshes": refs, "texture": sha(image), "format": "cs2-inspection-2"}
    write_once(cache / (recipe["texture"] + ".png"), image)
    identifier = sha(json.dumps(recipe, sort_keys=True).encode())
    base = cache / identifier
    file = base.with_suffix(".glb.gz")
    record = base.with_suffix(".json")
    if record.is_file() and file.is_file():
        meta = parse(record.read_bytes())
        if (
            meta.get("recipe") == recipe
            and sha(file.read_bytes()) == meta.get("gzip_sha256")
            and all(sha(paths[s["name"]].read_bytes()) == s["sha256"] for s in refs)
        ):
            return meta, file
    glb, missing = build_scene(paths, refs, image)
    content = gzip.compress(glb, compresslevel=2, mtime=0)
    meta = dict(
        recipe=recipe,
        unpacked=len(glb),
        glb_sha256=sha(glb),
        gzip_sha256=sha(content),
        preview_only_normals=missing,
        packed=len(content),
    )
    cache.mkdir(exist_ok=True, parents=True)
    tmp = base.with_suffix(".writing")
    tmp.write_bytes(content)
    tmp.replace(file)
    record.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
    return meta, file


def stages(info, evidence, ready, cache, manifest, prior_only=False):
    source = original(info, evidence, manifest)
    return {
        stage + str(i): prepare(cache, info, ready, data, i)
        for stage, data in [("b", source), ("a", None)]
        if data or not prior_only
        for i in range(3)
    }


def encoded(path, expected):
    data = path.read_bytes()
    require(sha(data) == expected, "Stale orbit cache")
    return b64encode(data)
