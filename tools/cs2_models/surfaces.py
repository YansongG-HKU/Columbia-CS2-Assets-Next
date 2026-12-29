"""Topology operations for the static, triangulated project exports. Unsupported layouts stop."""

import numpy as np
from pack import require
from static_fbx import prop

DATA = {
    "Normal": ("Normals", 3),
    "UV": ("UV", 2),
    "Tangent": ("Tangents", 3),
    "Binormal": ("Binormals", 3),
    "Color": ("Colors", 4),
}


def streams(geo):
    vertices = geo.one("Vertices").array().reshape(-1, 3)
    face = geo.one("PolygonVertexIndex").array().reshape(-1, 3)
    require((face[:, :2] >= 0).all() and (face[:, 2] < 0).all(), "Only source triangles supported")
    tri = face.copy()
    tri[:, 2] = ~tri[:, 2]
    require(tri.max() < len(vertices), "Vertex index")
    return vertices, tri


def attribute(geo, kind, field, width):
    layer = geo.one("LayerElement" + kind)
    data = layer.one(field).array().reshape(-1, width)
    mapping = layer.one("MappingInformationType").get()
    reference = layer.one("ReferenceInformationType").get()
    require(reference in ("IndexToDirect", "Direct"), "Unsupported FBX attribute reference")
    if reference == "IndexToDirect":
        indices = layer.one(field + "Index").array().ravel()
        require(indices.min() >= 0 and indices.max() < len(data), "FBX attribute index")
        data = data[indices]
    corners = geo.one("PolygonVertexIndex").array().ravel()
    if mapping in ("ByVertice", "ByVertex"):
        require(len(data) * 3 == geo.one("Vertices").array().size, "Per-vertex attribute count")
        data = data[np.where(corners < 0, ~corners, corners)]
    else:
        require(mapping == "ByPolygonVertex", "Unsupported FBX attribute mapping")
    require(len(data) == len(corners), "Attribute and polygon size differ")
    return data


def edges(tri):
    pairs = np.stack((tri, np.roll(tri, -1, axis=1)), axis=-1).reshape(-1, 2)
    _, ids, count = np.unique(np.sort(pairs, axis=1), axis=0, return_index=True, return_counts=True)
    return np.sort(ids), pairs[ids[count == 1]], count


def topology(geo, vertices, tri):
    require(len(tri) > 0 and tri.min() >= 0 and tri.max() < len(vertices), "Bad triangle list")
    geo.one("Vertices").put(vertices)
    raw = tri.copy()
    raw[:, 2] = ~raw[:, 2]
    geo.one("PolygonVertexIndex").put(raw)
    if geo.all("Edges"):
        geo.one("Edges").put(edges(tri)[0])


def retain(geo, keep):
    verts, tri = streams(geo)
    require(keep.dtype == bool and keep.shape == (len(tri),) and keep.any(), "Invalid retained set")
    used, inverse = np.unique(tri[keep], return_inverse=True)
    topology(geo, verts[used], inverse.reshape(-1, 3))
    remap_attributes(geo, keep, np.repeat(keep, 3))


def triangulate(geo, mesh):
    require(np.isin(mesh.sizes, [3, 4]).all(), "Cannot export diagnostic polygon fans")
    verts = geo.one("Vertices").array().reshape(-1, 3)
    raw = geo.one("PolygonVertexIndex").array()
    require(
        np.array_equal(np.flatnonzero(raw < 0), np.cumsum(mesh.sizes) - 1)
        and np.array_equal(np.where(raw < 0, ~raw, raw), mesh.indices),
        "Polygon stream differs",
    )
    tri = mesh.triangles()
    topology(geo, verts, mesh.indices[tri])
    parents = np.repeat(np.arange(len(mesh.sizes)), mesh.sizes - 2)
    remap_attributes(geo, parents, tri.ravel())
    return tri.ravel()


def remap_attributes(geo, keep, loops):
    for layer in geo.children:
        if layer.name in {
            "Properties70",
            "Vertices",
            "Edges",
            "PolygonVertexIndex",
            "GeometryVersion",
            "Layer",
        }:
            continue
        mapping = layer.one("MappingInformationType").get()
        reference = layer.one("ReferenceInformationType").get()
        if mapping == "AllSame" and layer.name == "LayerElementMaterial":
            continue
        if mapping == "ByPolygon" and layer.name in {"LayerElementSmoothing", "LayerElementMaterial"}:
            node = layer.one("Smoothing" if layer.name.endswith("Smoothing") else "Materials")
            node.put(node.array()[keep])
            continue
        suffix = layer.name.removeprefix("LayerElement")
        require(suffix in DATA and mapping == "ByPolygonVertex", f"Unsupported {layer.name} {mapping}")
        key, width = DATA[suffix]
        data = layer.one(key)
        require(
            len([c for c in layer.children if c.raw and c.raw[0][:1] in (b"d", b"f", b"i")])
            == (1 if reference == "Direct" else 2),
            f"Additional corner attributes {key}",
        )
        a = data.array().reshape(-1, width)
        if reference == "Direct":
            data.put(a[loops])
        else:
            require(reference == "IndexToDirect", reference)
            node = layer.one(key + "Index")
            idx = node.array()[loops]
            require(idx.min() >= 0 and idx.max() < len(a), key)
            rows, idx = np.unique(idx, return_inverse=True)
            data.put(a[rows])
            node.put(idx)


def normal(v):
    lengths = np.linalg.norm(v, axis=-1, keepdims=True)
    require((lengths > 1e-12).all(), "Degenerate direction")
    return v / lengths


def corner_basis(points, uv, normals):
    """Local orthonormal frame with handedness from the actual UV winding."""
    e1, e2 = points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]
    a, b = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    sign = np.sign(a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1])
    t = (e1 * b[:, 1, None] - e2 * a[:, 1, None]) * sign[:, None]
    u = np.repeat(t, 3, axis=0)
    tangent = normal(u - (u * normals).sum(1, keepdims=True) * normals)
    binormal = np.cross(normals, tangent) * np.repeat(sign, 3)[:, None]
    return tangent, binormal


def direct(geo, key, name, data):
    layer = geo.one("LayerElement" + key)
    layer.one("MappingInformationType").raw = [prop("ByPolygonVertex")]
    layer.one("ReferenceInformationType").raw = [prop("Direct")]
    layer.children = [
        c
        for c in layer.children
        if c.name in {"Version", "Name", "MappingInformationType", "ReferenceInformationType", name}
    ]
    layer.one(name).put(data)


def thicken(geo, mesh, stem, thickness=0.012):
    local, tri = streams(geo)
    require((mesh.sizes == 3).all() and np.array_equal(tri.ravel(), mesh.indices), "Topology mismatch")
    require(
        all(
            n.name
            in {
                "Vertices",
                "Edges",
                "PolygonVertexIndex",
                "GeometryVersion",
                "Properties70",
                "Layer",
                "LayerElementNormal",
                "LayerElementUV",
                "LayerElementSmoothing",
                "LayerElementTangent",
                "LayerElementBinormal",
            }
            for n in geo.children
        ),
        "Glass attributes need review",
    )
    # Merge position-only seams for a manifold boundary, never weld nearby parts.
    world, keep, inverse = np.unique(mesh.position, axis=0, return_index=True, return_inverse=True)
    tri = inverse.ravel()[tri]
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    # Only open components are extruded. Retain any existing solid and its seams.
    graph = coo_matrix(
        (np.ones(tri.size, np.uint8), (tri.ravel(), np.roll(tri, 1, axis=1).ravel())),
        shape=(len(world), len(world)),
    )
    labels = connected_components(graph, directed=False)[1]
    _, rim, old_count = edges(tri)
    open_faces = np.isin(labels[tri[:, 0]], np.unique(labels[rim[:, 0]]))
    sheet = tri[open_faces]
    _, rim, count = edges(sheet)
    require(len(rim) and count.max() <= 2, "Closed or non-manifold glass")
    require(
        len(np.unique(rim[:, 0])) == len(rim) and np.array_equal(np.sort(rim[:, 0]), np.sort(rim[:, 1])),
        "Branched glass rim",
    )
    p = world[sheet]
    nn = normal(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]))
    used = np.unique(sheet)
    d = np.zeros_like(world)
    for i in range(3):
        np.add.at(d, sheet[:, i], nn)
    d[used] = normal(d[used])
    require((np.sum(d[sheet] * nn[:, None], axis=2) > 0.40).all(), "Sharp or folded pane")
    require(
        np.min(np.linalg.norm(world[rim[:, 0]] - world[rim[:, 1]], axis=1)) > thickness * 1.2,
        "Glass rim too small",
    )
    # Solve the linear part from the orthogonal change of basis, supplied by the reader.
    mat = np.array(mesh.info["world_linear"])
    delta = (thickness * d[used]) @ np.linalg.inv(mat)
    v = local[keep]
    back = np.full(len(v), -1, np.int64)
    back[used] = np.arange(len(used)) + len(v)
    verts = np.vstack((v, v[used] - delta))
    a, b = rim.T
    sides = np.vstack((np.column_stack((b, a, back[a])), np.column_stack((b, back[a], back[b]))))
    result = np.vstack((tri, back[sheet[:, ::-1]], sides))
    _, open_edges, edge_use = edges(result)
    require(not len(open_edges) and (edge_use > 2).sum() == (old_count > 2).sum(), "Open output pane")
    # Project the complete exterior, including the thin edges, at a single
    # world-space scale. Retain the original UV profile in the audit record.
    from sheet_uv import profile, map_sheets

    chart_record = dict(before=profile(mesh.position[mesh.indices.reshape(-1, 3)], mesh.uv.reshape(-1, 3, 2)))
    uv, info = map_sheets(mesh, verts[result] @ mat, stem)
    chart_record.update(info)
    finish_shell(geo, verts, result, uv, mesh)
    return thickness, chart_record


def finish_shell(geo, verts, result, uv, mesh=None):
    """Build explicit corner attributes. Only a plain extrusion retains its front corner stream."""
    points = verts[result]
    normals = normal(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]))
    topology(geo, verts, result)
    corners = np.repeat(normals, 3, axis=0)
    old = geo.one("LayerElementNormal")
    if mesh is not None and old.one("MappingInformationType").get() == "ByPolygonVertex":
        original = old.one("Normals").array().reshape(-1, 3)
        if old.all("NormalsIndex"):
            original = original[old.one("NormalsIndex").array()]
        corners[: len(mesh.indices)] = original
    direct(geo, "Normal", "Normals", corners)
    direct(geo, "UV", "UV", uv)
    if geo.all("LayerElementTangent") or geo.all("LayerElementBinormal"):
        tangents, binormals = corner_basis(points, uv, normal(corners))
        direct(geo, "Tangent", "Tangents", tangents)
        direct(geo, "Binormal", "Binormals", binormals)
    for layer in geo.all("LayerElementSmoothing"):
        layer.one("MappingInformationType").raw = [prop("ByPolygon")]
        layer.one("ReferenceInformationType").raw = [prop("Direct")]
        layer.one("Smoothing").put(np.zeros(len(result)))


def reframe(geo, before, after):
    """Refresh only edited UV triangles in an existing explicit tangent frame."""
    if not (geo.all("LayerElementTangent") or geo.all("LayerElementBinormal")):
        return 0
    changed = np.any(before.uv != after.uv, axis=1).reshape(-1, 3).any(1)
    if not changed.any():
        return 0
    local, faces = streams(geo)
    indices = np.repeat(changed, 3)
    layer = geo.one("LayerElementNormal")
    require(layer.one("MappingInformationType").get() == "ByPolygonVertex", "Normal layout")
    n = layer.one("Normals").array().reshape(-1, 3)
    if layer.all("NormalsIndex"):
        n = n[layer.one("NormalsIndex").array()]
    points = local[faces[changed]]
    uv = after.uv[indices].reshape(-1, 3, 2)
    t, b = corner_basis(points, uv, normal(n[indices]))
    for name, replacement in (("Tangent", t), ("Binormal", b)):
        attr = geo.one("LayerElement" + name)
        require(
            attr.one("MappingInformationType").get() == "ByPolygonVertex"
            and attr.one("ReferenceInformationType").get() == "Direct",
            "Tangent layout",
        )
        node = attr.one(name + "s")
        values = node.array().reshape(-1, 3).copy()
        values[indices] = replacement
        node.put(values)
    return int(changed.sum())


def equivalent_faces(geo, mesh):
    """Only co-oriented exact surfaces with the same UVs and matching shading."""
    require((mesh.sizes == 3).all(), "Unexpected n-gons")
    _, labels = np.unique(mesh.position, axis=0, return_inverse=True)
    rows = labels.ravel()[mesh.indices.reshape(-1, 3)]
    turns = (rows.argmin(1)[:, None] + np.arange(3)) % 3
    canonical = (np.arange(len(rows))[:, None], turns)
    _, first, index = np.unique(rows[canonical], axis=0, return_index=True, return_inverse=True)
    original = first[index.ravel()]
    redundant = original != np.arange(len(rows))

    def compare(stream, width, tol):
        attr = stream.reshape(-1, 3, width)[canonical]
        return (np.abs(attr - attr[original]) <= tol).all((1, 2))

    redundant &= compare(mesh.uv, 2, 0) & compare(mesh.normal, 3, 1e-6)
    for layer in geo.children:
        if not layer.name.startswith("LayerElement"):
            continue
        key = layer.name.removeprefix("LayerElement")
        mapping = layer.one("MappingInformationType").get()
        if key in ("Normal", "UV") or mapping == "AllSame":
            continue
        if mapping == "ByPolygon" and key in ("Smoothing", "Material"):
            array = layer.one("Smoothing" if key == "Smoothing" else "Materials").array()
            redundant &= array[original] == array
            continue
        require(key in DATA and mapping == "ByPolygonVertex", "Unverified duplicate attribute")
        name, width = DATA[key]
        raw = layer.one(name).array().reshape(-1, width)
        if layer.all(name + "Index"):
            raw = raw[layer.one(name + "Index").array()]
        redundant &= compare(raw, width, 0 if key == "Color" else 1e-6)
    return redundant
