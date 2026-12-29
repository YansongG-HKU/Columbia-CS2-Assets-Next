"""Repair native window layers on the reviewed source FBX revisions only.

Use plane projection for intersections in metres and barycentric transfer
for new corner data. Reference the untrimmed Main when deciding which layer
owns an area. The final atlas check always uses the delivered Main.
"""

from collections import defaultdict
from pathlib import Path
import numpy as np
import shapely
from assessment import room_mapping, room_registration
from backing import append
from coincidence import intersecting, room_precision, sheet_contact
from geometry import read_mesh, measure, area_uv
from pack import parse, require, sha
from static_fbx import parse_fbx, encode_fbx
from surfaces import normal, retain

PROFILES = parse(Path(__file__).with_name("pane-hashes.json").read_bytes())


def triangles(m):
    return m.position[m.indices.reshape(-1, 3)]


def area(t):
    return np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2


def atlas(main, m):
    """Per-face coverage against the matching Main room atlas."""
    a, b = [shapely.polygons(mesh.uv.reshape(-1, 3, 2)) for mesh in (main, m)]
    i, j = shapely.STRtree(a).query(b)
    size = shapely.area(shapely.intersection(b[i], a[j]))
    active = size > 1.0e-12
    i, j, size = i[active], j[active], size[active]
    coverage = np.bincount(i, weights=size, minlength=len(b)) / shapely.area(b)
    return a, b, i, j, size, coverage


def master_planes(main, m):
    _, b, i, j, size, _ = atlas(main, m)
    used = np.argsort(-size, kind="stable")
    ids, idx = np.unique(i[used], return_index=True)
    owner = np.full(len(b), -1, int)
    owner[ids] = j[used[idx]]
    world = triangles(main)[owner]
    xyz = triangles(m)
    n = normal(np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]))
    depth = np.einsum("ij,ij->i", world.mean(1) - xyz.mean(1), n)
    return depth, owner


def clip_triangles(polygon, projection, world, uv, altitude):
    """Interpolate both the 3D triangle and the chart from the same weights."""
    sub = shapely.get_parts(shapely.constrained_delaunay_triangles(polygon))
    if not len(sub):
        return np.empty((0, 3, 3)), np.empty((0, 3, 2)), 0.0
    verts = shapely.get_coordinates(sub).reshape(-1, 4, 2)[:, :3]
    weights = (verts - projection[0]) @ np.linalg.inv(projection[1:] - projection[0])
    bary = np.concatenate([1 - weights.sum(2, keepdims=True), weights], axis=2)
    require(bary.min() > -1.0e-6, "Invalid barycentric position")
    bary = np.maximum(bary, 0.0)
    bary /= bary.sum(2, keepdims=True)
    points = bary @ world
    chart = bary @ uv
    largest = np.linalg.norm(points - np.roll(points, 1, axis=1), axis=2).max(1)
    lengths = area(points) * 2
    stable = (lengths > largest * altitude) & (np.abs(area_uv(chart)) > 1.2e-12)
    reverse = np.linalg.det(bary) < 0
    points[reverse] = points[reverse, ::-1]
    chart[reverse] = chart[reverse, ::-1]
    return points[stable], chart[stable], float(lengths[~stable].sum() * 0.5)


def export(raw, m, kept, new, charts, *, replacement=None, split=False):
    from rooms import put_uv
    from surfaces import reframe

    doc, _ = parse_fbx(raw)
    geo = doc.one("Objects").one("Geometry")
    if replacement is not None:
        put_uv(geo, replacement)
        reframe(geo, m, read_mesh(encode_fbx(doc)))
    retain(geo, kept)
    if len(new):
        local = (np.array(new) - m.info["pivot_m"]) @ np.linalg.inv(m.info["world_linear"])
        append(geo, local, np.array(charts))
    tips = separate_tips(geo, int(kept.sum())) if split else 0
    out = encode_fbx(doc)
    fresh = read_mesh(out)
    require(len(fresh.sizes) == int(kept.sum()) + len(new), "Window geometry count")
    return out, fresh, tips


def inset(prev, fresh, source):
    """Constrain only vertices which leave their source chart after a float32 read.

    New T junctions can round outside an untouched neighbouring triangle.
    Snap to the closest representable point inside both source footprints.
    """
    from geometry import overlap_mask

    if not len(fresh):
        return np.asarray(fresh)
    updated = fresh.copy()
    combined = np.vstack((prev, fresh))
    mask = (overlap_mask(combined) | overlap_mask(combined.astype("f").astype(float)))[len(prev) :]
    if mask.any():
        owners = source[mask]
        src = owners.repeat(3, axis=0)
        nearby = updated[mask].reshape(-1, 2)
        points = nearby.astype("f")
        # UV indices are positive in these rooms. Advance by 1 to 4 ULPs.
        offsets = np.array([(a, b) for a in range(-4, 5) for b in range(-4, 5)], np.int32)
        choices = (points[:, None, :].view(np.int32) + offsets).view(np.float32).astype(float)
        score = np.linalg.norm(choices - nearby[:, None], axis=2)

        def contains(s, p):
            d = s[:, 1:] - s[:, :1]
            weights = (p - s[:, :1]) @ np.linalg.inv(d)
            return (weights.min(-1) >= -1.0e-12) & (weights.sum(-1) <= 1.0 + 1.0e-12)

        inside = contains(src, choices) & contains(src.astype("f").astype(float), choices)
        score[~inside] = np.inf
        # Keep exact endpoints. Adjacent faces share the same rounded vertex.
        vertices = (np.abs(src - nearby[:, None]).max(2) < 1.0e-12).any(1)
        choose = (~vertices) & inside.any(1)
        nearby[choose] = choices[np.arange(len(nearby)), score.argmin(1)][choose]
        updated[mask] = nearby.reshape(-1, 3, 2)
    high = updated.copy()
    for distance in (1.0e-8, 4.0e-8, 1.0e-7, 2.0e-7, 4.0e-7):
        combined = np.vstack((prev, updated))
        touched = (overlap_mask(combined) | overlap_mask(combined.astype("f").astype(float)))[len(prev) :]
        if not touched.any():
            break
        delta = high[touched].mean(1, keepdims=True) - high[touched]
        updated[touched] = high[touched] + delta * distance / np.maximum(
            np.linalg.norm(delta, axis=2, keepdims=True), 1.0e-15
        )
    return updated


def regenstein(main, m):
    """Two stacked window sets start at the same sill. Keep the taller
    complete rectangle and unfold it upright in the same room. Assign the
    identical chart to all three tiers via the original UV triangle.
    """
    from rooms import arrange

    uv = main.uv.reshape(-1, 3, 2)
    xyz = main.position[main.indices.reshape(-1, 3)]
    cell = np.floor(uv.mean(1) * 5).astype(int)
    derivatives = np.linalg.inv(uv[:, 1:] - uv[:, :1]) @ (xyz[:, 1:] - xyz[:, :1])
    up = normal(derivatives[:, 1])[:, 1]
    bad = up < 0.95
    require(bad.sum() == 184 and (up[~bad] > 0.999).all(), "Library chart count")
    result = uv.copy()
    drop = np.zeros(len(xyz), bool)
    lo = xyz.min(1)
    hi = xyz.max(1)
    plan = np.column_stack((lo[:, ::2], hi[:, ::2]))
    horizontal = np.unique((plan[bad] * 1000).round(), axis=0)
    require(len(horizontal) == 46, "Expected 46 paired bays")
    jobs = defaultdict(list)
    for row in horizontal:
        ids = np.flatnonzero(bad & np.all((plan * 1000).round() == row, axis=1))
        require(len(ids) == 4 and not np.ptp(cell[ids], axis=0).any(), "Mismatched ground floor room")
        tallest = ids[np.argsort(-hi[ids, 1], kind="stable")[:2]]
        drop[ids] = True
        drop[tallest] = False
        pts = xyz[tallest]
        axis = np.abs(np.cross(pts[0, 1] - pts[0, 0], pts[0, 2] - pts[0, 0])).argmax()
        projected = shapely.polygons(np.delete(xyz[ids], axis, axis=2))
        retained = shapely.polygons(np.delete(pts, axis, axis=2))
        gap = shapely.union_all(projected).difference(shapely.union_all(retained))
        require(gap.area < 1.0e-7, "Incomplete library window")
        f = normal(np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0]))
        require(
            f[0] @ f[1] > 0.999 and abs(f[0, 1]) < 0.001 and np.ptp(lo[ids, 1]) < 1.0e-5, "Tilted paired bay"
        )
        right = np.cross([0.0, 1.0, 0.0], f[0])
        chart = np.stack([pts @ right, pts[:, :, 1]], axis=-1)
        chart -= chart.min((0, 1))
        chart *= 0.004
        jobs[tuple(cell[ids[0]])].append((tallest, chart, chart.max((0, 1))))
    for key, tasks in jobs.items():
        arrange(np.array(key), uv[~bad & np.all(cell == key, axis=1)], tasks, result)
    actual = m.uv.reshape(-1, 3, 2)
    remap = {x.tobytes(): i for i, x in enumerate(uv) if bad[i]}
    out = actual.copy()
    discarded = np.zeros(len(actual), bool)
    count = 0
    for i, t in enumerate(actual):
        if t.tobytes() in remap:
            k = remap[t.tobytes()]
            out[i] = result[k]
            discarded[i] = drop[k]
            count += 1
    require(discarded.sum() == 92 and count == 184, "Library room mismatch")
    return out, discarded


def separate_tips(geo, original_count):
    """Separate coincident tips of very acute cut triangles. Blender can
    otherwise import a zero corner normal even on a perfectly planar fan.
    """
    from surfaces import topology, streams

    pos, tri = streams(geo)
    coords = pos[tri]
    a = normal(np.roll(coords, 1, axis=1) - coords)
    b = normal(np.roll(coords, -1, axis=1) - coords)
    small = np.sum(a * b, axis=2) > 1.0 - 5.0e-7
    small[:original_count] = False
    used, c = np.unique(tri, return_counts=True)
    require(np.array_equal(used, np.arange(len(used))), "Loose vertex")
    active = small & (c[tri] > 1)
    track = np.arange(tri.size).reshape(tri.shape)
    first = np.full(len(pos), tri.size)
    np.minimum.at(first, tri, track)
    active &= first[tri] != track
    split = tri[active]
    if len(split):
        tri[active] = len(pos) + np.arange(len(split))
        topology(geo, np.vstack((pos, pos[split])), tri)
    return int(len(split))


def partition(raw, m, main, n):
    """Clip each window triangle against higher-priority co-oriented faces."""
    xyz = triangles(m)
    uv = m.uv.reshape(-1, 3, 2)
    cross = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    size = area(xyz)
    # Oblique bay windows meet at 45 degrees on Snell. Their source
    # endpoints drift by tens of micrometres on the same oblique plane.
    bay = n.startswith("SnellHitchcock")
    library = n.startswith("RegensteinLibrary")
    tolerance = 5.0e-5 if bay else 1.0e-6
    pairs = intersecting(xyz, tolerance)
    require(pairs, "No window contact in reviewed input " + n)
    if main is None:
        depth = np.zeros(len(xyz))
        owner = np.arange(len(xyz))
    else:
        depth, owner = master_planes(main, m)
    orphan = owner < 0
    redundant = np.zeros(len(xyz), bool)
    if library:
        uv, redundant = regenstein(m if main is None else main, m)
    heights = np.ptp(xyz[:, :, 1], axis=1)

    def priority(i):
        # Prefer the pane further out in the main facade. Ties use the
        # source face order, stable across tiers. Keep full-height library bays.
        score = -round(heights[i], 3) if library else round(-depth[i], 4)
        return score, owner[i], i

    remove = defaultdict(list)
    kept = ~(orphan | redundant)
    for i, j, _, same, _ in pairs:
        if not kept[i] or not kept[j]:
            continue
        require(same, "Opposing windows")
        front, behind = sorted((i, j), key=priority)
        remove[behind].append(front)
    new = []
    charts = []
    source = []
    uv_shift = 0.0
    loss = float(size[orphan].sum())
    for i, mask in sorted(remove.items()):
        axes = np.delete(np.arange(3), np.abs(cross[i]).argmax())
        orig = xyz[i][:, axes]
        tri = shapely.Polygon(orig)
        blockers = shapely.union_all(shapely.polygons(xyz[mask][:, :, axes]))
        if bay:
            blockers = shapely.buffer(blockers, 1.5e-6, join_style="mitre")
        result = shapely.difference(tri, blockers)
        kept[i] = False
        if result.is_empty:
            continue
        # Limit newly cut slivers. The library has 4.5 m long almost
        # collinear pieces just above 10 microns wide with no backing.
        points, tex, dropped = clip_triangles(result, orig, xyz[i], uv[i], 2.0e-5 if library else 1.0e-5)
        loss += dropped
        new.extend(points)
        charts.extend(tex)
        source.extend([i] * len(points))
    if new:
        original = np.asarray(charts)
        charts = inset(uv[kept], original, uv[source])
        uv_shift = float(np.max(abs(charts - original)))
        if main is not None:
            ref = shapely.polygons(main.uv.reshape(-1, 3, 2))
            uvs = shapely.polygons(charts)
            a, b = shapely.STRtree(ref).query(uvs)
            hit = shapely.area(shapely.intersection(uvs[a], ref[b])) > 1.0e-12
            remain = np.zeros(len(new), bool)
            remain[a[hit]] = True
            new = np.asarray(new)
            loss += float(area(new[~remain]).sum())
            new, charts = new[remain], charts[remain]
    require(loss < 1.0e-6 * size.sum() and uv_shift <= 1.0e-6, "Window loss outside tolerances")
    out, fresh, tips = export(
        raw, m, kept, new, charts, replacement=uv if library else None, split=n.startswith("SaiehHall")
    )
    report = dict(
        tolerance_m=tolerance,
        contact_pairs=len(pairs),
        pair_area_m2=sum(row[2] for row in pairs),
        unregistered=int(orphan.sum()),
        repeated_bay_faces=int(redundant.sum()),
        replaced=int((~kept).sum()),
        inserted=len(new),
        tip_splits=tips,
        unstable_pieces_and_orphans_m2=loss,
        precision_adjustment=uv_shift,
        bay_edge_allowance_m=1.5e-6 if bay else 0.0,
    )
    return out, fresh, report


def footprint(main, m, raw, n):
    """Use the actual Main footprint, including UV holes and separate islands."""
    tar = m.uv.reshape(-1, 3, 2)
    xyz = triangles(m)
    chart, other, i, j, _, cover = atlas(main, m)
    hits = cover < 0.999
    keep = ~hits
    require(hits.any(), "No chart to refine " + n)
    sources = []
    new = []
    uvs = []
    discarded = 0.0
    for ix in np.flatnonzero(hits):
        domain = shapely.union_all(chart[j[i == ix]])
        part = other[ix].intersection(domain).simplify(1.0e-11, preserve_topology=True)
        # Narrow strips from the simplified D'Angelo curtain wall are
        # below single precision near room boundaries.
        points, coords, loss = clip_triangles(
            part, tar[ix], xyz[ix], tar[ix], 4.0e-5 if n.startswith("DAngelo") else 1.0e-5
        )
        discarded += loss
        new.extend(points)
        uvs.extend(coords)
        sources.extend([int(ix)] * len(points))
    charts = inset(tar[keep], np.array(uvs), tar[sources]) if new else []
    uv_shift = float(np.max(abs(charts - uvs))) if new else 0.0
    require(uv_shift < 1.0e-6 and discarded < area(xyz).sum() * 1.0e-6, "Unstable window footprint " + n)
    out, fresh, tips = export(raw, m, keep, new, charts, split=True)
    delta = area(xyz).sum() - area(triangles(fresh)).sum()
    require(-1.0e-6 < delta < 0.011 * area(xyz).sum(), "Unexpected footprint loss " + n)
    return (
        out,
        fresh,
        dict(
            replaced=int(hits.sum()),
            inserted=len(new),
            tip_splits=tips,
            trimmed_m2=float(delta),
            unstable_pieces_m2=discarded,
            precision_adjustment=uv_shift,
        ),
    )


def align(main, m, raw):
    """Use the nearest room's affine map on parallel walls only, preserving recess depth."""
    _, owner = master_planes(main, m)
    ids = np.flatnonzero(owner >= 0)
    take = owner[ids]
    source = main.uv.reshape(-1, 3, 2)[take]
    far = m.uv.reshape(-1, 3, 2)
    xyz = triangles(m)
    wall = triangles(main)[take]
    front = normal(np.cross(wall[:, 1] - wall[:, 0], wall[:, 2] - wall[:, 0]))
    before = normal(np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]))
    weights = (far[ids] - source[:, :1]) @ np.linalg.inv(source[:, 1:] - source[:, :1])
    exact = wall[:, :1] + weights @ (wall[:, 1:] - wall[:, :1])
    depth = np.sum((xyz[ids] - exact) * front[:, None], axis=2)
    projected = exact + depth[:, :, None] * front[:, None]
    alignment = np.sum(front * before[ids], axis=1)
    distance = np.max(np.linalg.norm(projected - xyz[ids], axis=2), axis=1)
    change = (alignment > 0.99999) & (distance > 0.0028)
    require(change.any() and distance[change].max() < 0.051, "Unexpected facade offset")
    keep = np.ones(len(xyz), bool)
    keep[ids[change]] = False
    after = projected[change]
    out, fresh, tips = export(raw, m, keep, after, far[~keep], split=True)
    return (
        out,
        fresh,
        dict(adjusted=int(change.sum()), max_correction_m=float(distance[change].max()), tip_splits=tips),
    )


def revise(raw, n, record, original_main, final_main):
    spec = PROFILES[n]
    require(
        record["input_sha256"] == spec["input"] and sha(raw) == spec["intermediate"] and not record["review"],
        "Unreviewed window input " + n,
    )
    original = read_mesh(raw)
    if original_main is not None:
        require(sha(original_main) == spec["original_main"], "Unexpected window atlas " + n)
        main = read_mesh(original_main)
        actual = read_mesh(final_main)
    else:
        require("_LOD" not in n and sha(raw) == spec["original_main"], "No window atlas " + n)
        main = actual = None
    info = dict(intermediate_sha256=sha(raw), intermediate_triangles=len(original.sizes))
    changes = record["changes"]
    current = original
    out = raw
    if spec.get("align"):
        out, current, info["alignment"] = align(main, current, out)
        changes.append("align_facade_panes")
    if spec.get("clip"):
        out, current, info["partition"] = partition(out, current, main, n)
        changes.append("partition_window_layers")
        if n.startswith("RegensteinLibrary"):
            changes.append("upright_library_bays")
    if spec.get("coverage"):
        out, current, info["footprint"] = footprint(actual, current, out, n)
        changes.append("trim_room_footprints")
    if actual is not None:
        info["registration"] = room_registration(actual, current)
        info["mapping"] = room_mapping(actual, current)
        fit = info["registration"]
        require(
            not fit["unmatched"]
            and not fit["crossed_cells"]
            and info["mapping"]["outside_fraction"] <= 1.0e-5,
            "Window chart drift " + n,
        )
    info["fp32"] = room_precision(current, n)
    info["residual"] = sheet_contact(current, n)
    after = measure(current, n)
    require(
        not after["flags"] and all(after[k] == original.info[k] for k in ("axes", "pivot_m", "world_linear")),
        "Invalid window output " + n + str(after["flags"]),
    )
    info["area_before_m2"] = float(area(triangles(original)).sum())
    info["area_after_m2"] = float(area(triangles(current)).sum())
    record["details"]["native_panes"] = info
    record.update(output_sha256=sha(out), after=after)
    return out, record
