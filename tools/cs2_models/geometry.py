"""Independent measurement of static FBX files using ufbx, no external file loads."""

from dataclasses import dataclass
import hashlib
import numpy as np
import shapely
import ufbx
from pack import require
from static_fbx import SUB


@dataclass
class Mesh:
    position: np.ndarray
    indices: np.ndarray
    normal: np.ndarray
    uv: np.ndarray
    sizes: np.ndarray
    info: dict

    def triangles(self):
        if (self.sizes == 3).all():
            return np.arange(len(self.indices)).reshape(-1, 3)
        if (self.sizes <= 4).all():
            return split_quads(self.position[self.indices], self.sizes)
        # Fan triangles used only for archive diagnostics on larger polygons.
        start = np.cumsum(self.sizes) - self.sizes
        root = np.repeat(start, self.sizes - 2)
        nxt = np.arange(len(root)) + 2 * np.repeat(np.arange(len(start)), self.sizes - 2) + 1
        return np.column_stack((root, nxt, nxt + 1))

    def fingerprint(self):
        dig = hashlib.sha256()
        for a in (self.position, self.indices, self.normal, self.uv, self.sizes):
            dig.update(repr(a.shape).encode())
            dig.update(a.tobytes())
        return dig.hexdigest()


def split_quads(corners, sizes):
    """Select a valid shorter diagonal. Corner IDs refer to the original polygon streams."""
    require(np.isin(sizes, [3, 4]).all() and sizes.sum() == len(corners), "Only triangles and quads")
    starts = np.cumsum(sizes) - sizes
    repeated = np.repeat(starts, sizes - 2)
    rows = repeated[:, None] + np.arange(3)
    quad = starts[sizes == 4, None] + np.arange(4)
    if len(quad):
        p = corners[quad]

        # Test both oriented triangle pairs against folding before comparing
        # lengths, as in ufbx_catch_triangulate_face. Work in world metres.
        def score(q):
            e = q[:, 2] - q[:, 0]
            normals = np.cross(q[:, [1, 3]] - q[:, [0]], e[:, None])
            lengths = np.linalg.norm(normals, axis=2)
            valid = lengths.min(1) > 1e-14
            cos = -np.einsum("ij,ij->i", normals[:, 0], normals[:, 1]) / np.maximum(lengths.prod(1), 1e-30)
            return np.where(valid, cos, -2.0), np.einsum("ij,ij->i", e, e)

        a, first = score(p)
        b, second = score(np.roll(p, -1, axis=1))
        require((np.maximum(a, b) > -1.0).all(), "Folded or degenerate quadrilateral")
        use_other = np.where(np.minimum(a, b) < 0, b > a, second + 1e-12 < first)
        quad[use_other] = np.roll(quad[use_other], -1, axis=1)
        dest = (np.cumsum(sizes - 2) - 2)[sizes == 4]
        rows[dest] = quad[:, [0, 1, 2]]
        rows[dest + 1] = quad[:, [2, 3, 0]]
    return rows


def read_mesh(data):
    scene = ufbx.load_memory(data, load_external_files=False, ignore_animation=True, strict=True)
    require(len(scene.meshes) == 1, "Single mesh required")
    return evaluate(scene, scene.meshes[0])


def evaluate(scene, mesh):
    require(len(mesh.instances) == 1, "Mesh instances require separate staging")
    node = mesh.instances[0]
    settings = scene.settings
    axes = settings.axes
    up = int(axes.up)
    require(up < 6, "Unknown vertical axis")
    scale = settings.unit_meters
    transform = np.asarray(node.geometry_to_world, dtype=float)
    uv, normal = mesh.vertex_uv, mesh.vertex_normal
    require(
        uv.exists and normal.exists and mesh.num_vertices and mesh.num_faces,
        "Missing positions, UVs or normals",
    )
    require(
        not mesh.num_empty_faces and not mesh.num_point_faces and not mesh.num_line_faces,
        "Non-polygon geometry",
    )
    sizes = (
        np.full(mesh.num_faces, 3, dtype=np.int32)
        if mesh.max_face_triangles == 1
        else np.fromiter((f.num_indices for f in mesh.faces), dtype=np.int32)
    )
    require(int(sizes.sum()) == mesh.num_indices and np.min(sizes) >= 3, "Invalid polygon sizes")
    verts = np.asarray(mesh.vertices, dtype=float)
    idx = np.asarray(mesh.vertex_indices, dtype=np.int32)
    pos = (verts @ transform[:3] + transform[3]) * scale
    norm = np.asarray(normal.values, dtype=float)[np.asarray(normal.indices, dtype=np.int32)]
    norm = norm @ np.linalg.inv(transform[:3]).T
    norm /= np.maximum(np.linalg.norm(norm, axis=1, keepdims=True), 1e-30)
    tex = np.asarray(uv.values, dtype=float)[np.asarray(uv.indices, dtype=np.int32)]
    require(
        len(tex) == len(idx) == len(norm) and 0 <= idx.min() and idx.max() < len(verts), "Invalid corners"
    )
    require(all(np.isfinite(a).all() for a in (pos, tex, norm, transform)), "Non-finite geometry")
    require(mesh.num_triangles == len(idx) - 2 * len(sizes), "Triangle count mismatch")
    info = dict(
        version=scene.metadata.version,
        mesh=mesh.name,
        object=node.name,
        materials=[item.name for item in mesh.materials],
        videos=len(scene.videos),
        textures=len(scene.textures),
        uv_sets=len(mesh.uv_sets),
        triangles=mesh.num_triangles,
        vertices=len(pos),
        polygons=mesh.num_faces,
        axes=[int(axes.right), up, int(axes.front)],
        meters_per_unit=scale,
        world_linear=(transform[:3] * scale).tolist(),
        pivot_m=(transform[3] * scale).round(7).tolist(),
        min_m=pos.min(0).round(6).tolist(),
        max_m=pos.max(0).round(6).tolist(),
        dimensions_m=np.ptp(pos, axis=0).round(5).tolist(),
        warnings=len(scene.metadata.warnings),
    )
    return Mesh(pos, idx, norm, tex, sizes, info)


def area_uv(t):
    a, b = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    return (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2


def overlap_mask(t):
    """Edge-only contact and coincident points do not have positive UV area."""
    if not len(t):
        return np.zeros(0, bool)
    polys = shapely.polygons(t)
    tree = shapely.STRtree(polys)
    hit = np.zeros(len(t), bool)
    for i in range(0, len(t), 128):
        a, b = tree.query(polys[i : i + 128])
        a += i
        test = a < b
        a, b = a[test], b[test]
        for j in range(0, len(a), 4000):
            x, y = a[j : j + 4000], b[j : j + 4000]
            keep = shapely.area(shapely.intersection(polys[x], polys[y])) > 1e-13
            hit[x[keep]] = True
            hit[y[keep]] = True
    return hit


def overlap_faces(t):
    return int(overlap_mask(t).sum())


def edge_diagnostics(ordered):
    """Geometric edges after exact position matching, independent of UV seams.

    Open window planes and deliberately omitted building bottoms have boundary
    edges by design. Duplicate opposing faces need their own review. None of
    these counts alone justifies welding, capping, or flipping a mesh.
    """
    ids = ordered.astype(np.int64, copy=False)
    base = int(ids.max()) + 1
    require(0 < base < 2**30, "Unsupported vertex range")
    a = ids.ravel()
    b = ids[:, [1, 2, 0]].ravel()
    same = a == b
    if same.any():
        a, b = a[~same], b[~same]
    if not len(a):
        return dict(edges=0, boundary_edges=0, overconnected_edges=0, orientation_conflicts=0)
    # The low bit is direction. Equal undirected edges sort together.
    code = (np.minimum(a, b) * base + np.maximum(a, b)) * 2 + (a > b)
    code.sort()
    pair = code >> 1
    start = np.r_[0, np.flatnonzero(pair[1:] != pair[:-1]) + 1]
    count = np.diff(np.r_[start, len(code)])
    two = start[count == 2]
    return dict(
        edges=len(start),
        boundary_edges=int((count == 1).sum()),
        overconnected_edges=int((count > 2).sum()),
        orientation_conflicts=int((code[two] == code[two + 1]).sum()),
    )


def measure(m, stem, *, deep=True):
    result = m.info.copy()
    sub = SUB.search(stem)
    tris = m.triangles()
    xyz = m.position[m.indices[tris]]
    uv = m.uv[tris]
    cross = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    lengths = np.linalg.norm(cross, axis=1)
    orientation = np.einsum("ij,ij->i", cross, m.normal[tris].mean(axis=1))
    _, xyzid = np.unique(m.position, axis=0, return_inverse=True)
    ordered = xyzid.ravel()[m.indices[tris]]
    faces = np.sort(ordered, axis=1)
    # Canonicalize the three cyclic permutations without equating opposite
    # winding. Shared walls can have different UVs on the opposite side.
    start = ordered.argmin(axis=1)
    oriented = ordered[np.arange(len(tris))[:, None], (start[:, None] + np.arange(3)) % 3]
    oriented_count = len(np.unique(oriented, axis=0))
    unoriented_count = len(np.unique(faces, axis=0))
    result.update(
        degenerate=int((lengths <= 2e-12).sum()),
        duplicate=int(len(faces) - oriented_count),
        opposing_pairs=int(oriented_count - unoriented_count),
        reversed_normals=int((orientation < -1e-7 * lengths).sum()),
        zero_normals=int((np.linalg.norm(m.normal, axis=1) < 1e-6).sum()),
        zero_uv=int((np.abs(area_uv(uv)) <= 1e-14).sum()),
        uv_outside=int(((m.uv < -1e-7) | (m.uv > 1.0000001)).any(axis=1).sum()),
        uv_min=m.uv.min(0).round(7).tolist(),
        uv_max=m.uv.max(0).round(7).tolist(),
        digest=m.fingerprint(),
    )
    if deep:
        result["topology"] = edge_diagnostics(ordered)
    if sub and deep:
        result["overlap"] = overlap_faces(uv[np.abs(area_uv(uv)) > 1e-14])
        if sub[1] == "Win":
            cells = np.clip(np.floor(5 * uv), 0, 4)
            result["room_crossings"] = int(np.any(np.ptp(cells, axis=1) > 0, axis=1).sum())
            up = result["axes"][1]
            height = xyz[:, :, up // 2] * (-1 if up % 2 else 1)
            v = uv[:, :, 1]
            h = height - height.mean(axis=1, keepdims=True)
            dv = v - v.mean(axis=1, keepdims=True)
            result["downward_v"] = int(((h * dv).sum(axis=1) < -1e-10).sum())
            result["room_cells"] = len(np.unique(np.floor(5 * uv.mean(1)), axis=0))
        if sub[1] == "Gls":
            result["boundary_edges"] = result["topology"]["boundary_edges"]
            result["overconnected_edges"] = result["topology"]["overconnected_edges"]
    flags = []
    if stem != result["mesh"] or stem != result["object"]:
        flags.append("internal_name")
    if bool(result["materials"]) if sub else result["materials"] not in [[stem], [stem + "_Mtl"]]:
        flags.append("material")
    if result["textures"] or result["videos"]:
        flags.append("preview_media")
    if result["version"] != 7500:
        flags.append("binary_profile")
    if max(map(abs, result["pivot_m"])) > 1e-5:
        flags.append("pivot")
    for key in (
        "warnings",
        "degenerate",
        "duplicate",
        "zero_normals",
        "zero_uv",
        "reversed_normals",
        "uv_outside",
        "overlap",
        "room_crossings",
        "downward_v",
        "boundary_edges",
    ):
        if result.get(key):
            flags.append(key)
    if result["uv_sets"] != 1:
        flags.append("uv_sets")
    result["flags"] = flags
    return result
