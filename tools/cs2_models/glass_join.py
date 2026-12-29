"""Join overlapping solid sheets without welding unrelated near-coincident parts.

Split panels at non-manifold edges. Use oriented solid union only where the
individual panels already form volumes. The open Cathey lobby is the sole
special case. A scale-aware mitre uses its actual two faces as the gauge.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from coincidence import intersecting
from geometry import edge_diagnostics, read_mesh, measure
from pack import require, sha
from retopology import exterior, check_exterior
from sheet_uv import map_sheets
from static_fbx import parse_fbx, encode_fbx
from surfaces import finish_shell, normal, streams

GLAZING = {
    "BoothHarperCenter_Gls": "15300bbbc4f7462137a11bf958ea5b14c3dce624fc8104f1f91c8f4d5130810d",
    "BoothHarperCenter_LOD1_Gls": "1421e864b95e80b536db858e61f9419bfcc2f1188fd54f3471b5c41bac83eea7",
    "BoothHarperCenter_LOD2_Gls": "0b5cef460b907e4e7cc4d4cc0ee154523337747229800faabc836c61816e2049",
    "CatheyDining_Gls": "ab5848aa20d3fec73dc4b5b47261a9b9edbc9462a30c94478a874860be18973f",
    "CatheyDining_LOD1_Gls": "9d98509a37c1e4622592c472335d4681760fd9ea024b32a3ebd28123b22f000f",
    "DavidRubensteinForum_Gls": "c03967407e6324e4a80c0f50107cd58f33471e7ad7d6879a4b629eec327ccb5d",
    "DavidRubensteinForum_LOD1_Gls": "edc152a93b20b33fd0e9afbbdcd52eda85033b1ecf6a1b259f6b7bc3eadf2ce3",
    "EdwardHLeviHall_Gls": "22dc32e84fc55216d35a269657e923f7e2bda828eb9247c5359de8cc0d660347",
    "EdwardHLeviHall_LOD1_Gls": "c5a522a61f0ff771751bfa5f76976bcfa2674904e5439ee33dd82a98f44e1db8",
    "WilliamEckhardtResearchCenter_LOD2_Gls": "e8b77894b9e99fdbb629dd741e4a21091a5da4853db150959e0468a21da402c8",
}


def break_apart(faces):
    edgepairs = np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1).reshape(-1, 2)
    unique, idx, c = np.unique(np.sort(edgepairs, axis=1), axis=0, return_inverse=True, return_counts=True)
    idx = idx.ravel()
    used = np.flatnonzero(c[idx] == 2)
    rows = used[np.argsort(idx[used])].reshape(-1, 2) // 3
    graph = coo_matrix((np.ones(len(rows)), (rows[:, 0], rows[:, 1])), shape=(len(faces), len(faces)))
    count, labels = connected_components(graph, directed=False)
    return [faces[labels == i] for i in range(count)]


def parts(pos, faces):
    import manifold3d as mf

    out = []
    for group in break_apart(faces):
        used, idx = np.unique(group, return_inverse=True)
        new = idx.reshape(-1, 3)
        solid = mf.Manifold(
            mf.Mesh64(np.ascontiguousarray(pos[used], np.float64), np.ascontiguousarray(new, dtype=np.uint64))
        )
        require(solid.volume() > 0 and solid.num_tri() > 0, "Unoriented source panel")
        out.append(solid)
    return out


def ribbon(outer, thickness):
    """Join adjacent panes with a continuous mitred inner skin."""
    line = outer[:, 0, :2]
    tangents = normal(np.diff(line, axis=0))
    n = tangents[:, ::-1] * [-1.0, 1.0]
    bend = (n[1:] + n[:-1]) / (1.0 + np.einsum("ij,ij->i", n[1:], n[:-1]))[:, None]
    inset = np.vstack((n[0], bend, n[-1])) * thickness
    inner = outer.copy()
    inner[:, :, :2] += inset[:, None]
    xyz = np.concatenate([outer, inner[:, ::-1]], axis=1).reshape(-1, 3)
    sides = []
    for j in range(len(outer) - 1):
        for k in range(4):
            x = 4 * j + k
            y = 4 * j + (k + 1) % 4
            sides.extend([[x, x + 4, y], [y, x + 4, y + 4]])
    i = 4 * (len(outer) - 1)
    sides.extend([[0, 1, 2], [0, 2, 3], [i, i + 2, i + 1], [i, i + 3, i + 2]])
    return xyz, np.asarray(sides)


def cathey(pos, faces):
    groups = break_apart(faces)
    count = len(groups) - 6
    require(count in (16, 32), "Unexpected panel group count")
    seq = [count + 1, *range(count), count]
    outer = []
    for a, b in zip(seq, seq[1:]):
        shared = np.intersect1d(groups[a], groups[b])
        require(len(shared) == 2, "Missing shared upright")
        pair = pos[shared]
        outer.append(pair[np.argsort(pair[:, 2])])
    for i, x in ((0, -20.0), (-1, 22.0)):
        q = pos[np.unique(groups[seq[i]])]
        end = q[abs(q[:, 0] - x) < 0.00001]
        require(len(end) == 2, "Unexpected end of glass")
        outer.insert(0 if i == 0 else len(outer), end[np.argsort(end[:, 2])])
    curtain = np.array(outer)
    require(
        np.ptp(curtain[:, 0, 2]) < 0.00001 and np.max(abs(curtain[:, 1, :2] - curtain[:, 0, :2])) < 0.00001,
        "Non-vertical curtain wall",
    )
    entries = pos[np.unique(np.vstack(groups[count + 2 :]))]
    lo, hi = entries[:, 2].min(), entries[:, 2].max()
    door = np.array(
        [[[x, y, lo], [x, y, hi]] for x, y in [(-5.0, -10.5), (-5.0, -14.0), (5.0, -14.0), (5.0, -10.5)]]
    )
    require(abs(lo - 0.35) < 1.0e-5 and abs(hi - 3.6) < 1.0e-5, "Vestibule height")
    require(
        all(abs(entries[:, 0] - x).min() < 1.0e-5 for x in (-5.0, -4.94, 4.94, 5.0))
        and all(abs(entries[:, 1] - x).min() < 1.0e-5 for x in (-10.5, -13.94, -14.0)),
        "Unexpected vestibule gauge",
    )
    wall, a = ribbon(curtain, 0.07)
    # Preserve the two source surfaces and air gap on the glazed entry.
    # The outer skin faces out, the interior layer faces the vestibule.
    lobby, b = ribbon(door, 0.012)
    inner = door[::-1].copy()
    inner[:, :, 0] -= np.sign(inner[:, :, 0]) * 0.06
    inner[1:3, :, 1] += 0.06
    inside, c = ribbon(inner, 0.012)
    return np.vstack((wall, lobby, inside)), np.vstack((a, b + len(wall), c + len(wall) + len(lobby)))


def retriangulate(v, f, include=0.001):
    """Repair slender corner fans on flat, joined glass ends. No vertex is moved."""
    import shapely

    work = f.copy()
    xyz = v[f]
    edges = np.roll(xyz, 1, axis=1) - xyz
    normal = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    height = np.linalg.norm(normal, axis=1) / np.linalg.norm(edges, axis=2).max(1)
    narrow = np.flatnonzero(height < include)
    pending = set()
    for i in narrow:
        axis = int(np.abs(normal[i]).argmax())
        require(np.ptp(xyz[i, :, axis]) < 1.0e-11, "Non-planar glass patch")
        pending.add((axis, float(xyz[i, 0, axis]), int(np.sign(normal[i, axis]))))
    changed = 0
    for axis, z, sign in sorted(pending):
        keep = np.flatnonzero((np.abs(xyz[:, :, axis] - z).max(1) < 1.0e-11) & (normal[:, axis] * sign > 0))
        if not np.intersect1d(keep, narrow).size:
            continue
        flat = [(axis + 1) % 3, (axis + 2) % 3]
        xy = v[:, flat]
        ids = np.unique(f[keep])
        keys = {tuple(xy[i]): int(i) for i in ids}
        require(len(keys) == len(ids), "Multiple glass levels")
        source = shapely.polygons(xy[f[keep]])
        region = shapely.union_all(source)
        require(
            shapely.is_valid(region) and abs(region.area - shapely.area(source).sum()) < 1.0e-8,
            "Glass self-intersection",
        )
        tris = shapely.get_parts(shapely.constrained_delaunay_triangles(region))
        require(
            len(tris) == len(keep)
            and shapely.symmetric_difference(region, shapely.union_all(tris)).area < 1.0e-9,
            "Glass coverage changed",
        )
        rebuilt = np.array([[keys[tuple(p)] for p in sh.exterior.coords[:-1]] for sh in tris])
        a, b, c = xy[rebuilt].transpose(1, 0, 2)
        x = b - a
        y = c - a
        flip = (x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]) * sign < 0
        rebuilt[flip] = rebuilt[flip, ::-1]
        require(np.array_equal(np.unique(rebuilt), ids), "Glass boundary changed")
        work[keep] = rebuilt
        changed += len(keep)
    return work, changed


def join(blob, stem, record):
    import manifold3d as mf

    require(GLAZING[stem] == record["input_sha256"] and not record["review"], "Different glass input")
    mesh = read_mesh(blob)
    old = mesh.position[mesh.indices.reshape(-1, 3)]
    axes = normal(np.cross(old[:, 1] - old[:, 0], old[:, 2] - old[:, 0]))
    require((np.einsum("ij,ij->i", mesh.normal, axes.repeat(3, 0)) > 0.99999).all(), "Curved glass shading")
    before = intersecting(old)
    require(before, "No coplanar contact")
    doc, _ = parse_fbx(blob)
    geo = doc.one("Objects").one("Geometry")
    pos, tri = streams(geo)
    raw = edge_diagnostics(tri)
    if raw["boundary_edges"]:
        pos, idx = np.unique(pos, axis=0, return_inverse=True)
        tri = idx.ravel()[tri]
    if stem.startswith("CatheyDining"):
        pos, tri = cathey(pos, tri)
    # The folded roof meets four planar panels at single precision seams.
    # Resnap in local metres before union. No global mesh decimation.
    digits = 4 if stem.startswith("BoothHarperCenter") else 6 if stem.startswith("CatheyDining") else 5
    solids = parts(pos.round(digits), tri)
    obj = mf.Manifold.batch_boolean(solids, mf.OpType.Add)
    require(obj.status() == mf.Error.NoError, "Solid union failed")
    reduced = obj.as_original().simplify(0.00004)
    data = reduced.to_mesh64()
    v = np.array(data.vert_properties, dtype=np.float64)
    faces = np.array(data.tri_verts, dtype=np.int64)
    changed = 0
    if stem.startswith("DavidRubensteinForum"):
        # The original diagonal across each 28 m strip left 11.6 micrometre
        # slivers. Blender rounds FBX vertex positions independently of UVs.
        faces, changed = retriangulate(v, faces)
        require(changed and len(faces) == 424, "Unexpected glass arrangement")
    coords = v[faces]
    edges = np.roll(coords, 1, axis=1) - coords
    height = np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1) / np.linalg.norm(edges, axis=2).max(1)
    require(np.min(height) > 1.0e-5 and abs(obj.volume() - reduced.volume()) < 0.01, "Unstable glass union")
    charts, uv = map_sheets(mesh, coords @ np.asarray(mesh.info["world_linear"]), stem)
    finish_shell(geo, v, faces, charts)
    out = encode_fbx(doc)
    new = read_mesh(out)
    after = measure(new, stem)
    require(
        not after["flags"]
        and all(after[k] == record["before"][k] for k in ("axes", "pivot_m", "world_linear")),
        "Invalid joined glass " + str(after["flags"]),
    )
    for key in ("min_m", "max_m"):
        require(np.allclose(mesh.info[key], new.info[key], atol=0.00001, rtol=0), "Glass extents changed")
    for stats in (after["topology"], edge_diagnostics(new.indices.reshape(-1, 3))):
        require(
            not (stats["boundary_edges"] or stats["overconnected_edges"] or stats["orientation_conflicts"]),
            "Glass topology",
        )
    require(not intersecting(new.position[new.indices.reshape(-1, 3)]), "Unresolved glass overlap")
    test = exterior(mesh, new, [], res=384)
    check_exterior(test)
    detail = dict(
        intermediate_sha256=sha(blob),
        intermediate_triangles=len(old),
        raw_topology=raw,
        pair_count=len(before),
        pair_area_m2=sum(item[2] for item in before),
        solids=len(solids),
        minimum_altitude_m=float(np.min(height)),
        snap_m=10.0**-digits,
        volume_before_union_m3=sum(s.volume() for s in solids),
        union_m3=obj.volume(),
        simplified_m3=reduced.volume(),
        projection=test,
        final_uv=uv,
    )
    if stem.startswith("CatheyDining"):
        detail.update(curtain_thickness_m=0.07, vestibule_gap_m=0.036, vestibule_pane_m=0.012)
    if changed:
        require(height.min() > 0.01, "Narrow glass corner remains")
        detail["retriangulated_faces"] = changed
        record["changes"].append("retriangulate_glass_caps")
    record["details"]["glass_union"] = detail
    record["changes"].append("join_glass_solids")
    record.update(output_sha256=sha(out), after=after)
    return out, record
