"""Recover budget first from redundant coplanar faces, then reviewed LOD interiors."""

import numpy as np

from depth_check import correspondence
from lod import raster, project, CHECK
from support import points, trace, front_support
from surface_split import PrecisionError


def free_faces(mesh, shown, edits):
    mapping = correspondence(mesh, shown)
    free = np.zeros(len(mesh.sizes), bool)
    free[mapping[mapping >= 0]] = True
    for edit in edits:
        free[edit.parents] = False
        free[edit.above] = False
    return mapping, free


def redundant(contacts, shown, edits, count):
    """Remove an opaque triangle only if a retained union demonstrably covers it."""
    if count <= 0:
        return []
    body = contacts.body
    _, free = free_faces(body.mesh, shown, edits)
    pairs = np.concatenate([contacts.pairs, contacts.pairs[:, ::-1]])
    a, b = pairs.T
    # A triangle supporting a previous removal may not itself be removed.
    area = np.tile(contacts.same[:, 2], 2)
    visible = np.tile(contacts.visible, 2)
    sums = np.bincount(a, weights=area, minlength=len(free))
    seen = np.bincount(a, weights=visible, minlength=len(free))
    choose = np.flatnonzero(free & (sums >= body.area - 1.0e-9) & (sums > 0) & (seen == 0))
    if not len(choose):
        return []
    choose = choose[np.lexsort((choose, body.area[choose]))]
    order = np.argsort(a, kind="stable")
    offsets = np.r_[0, np.cumsum(np.bincount(a, minlength=len(free)))]
    result = []
    for key in choose:
        if not free[key]:
            continue
        ids = b[order[offsets[key] : offsets[key + 1]]]
        above = ids[free[ids]]
        if not len(above):
            continue
        try:
            change = body.cut([key], above)
        except PrecisionError:
            continue
        if change.cost == -1 and change.error < 1.0e-9:
            result.append(change)
            free[key] = False
            free[above] = False
            if len(result) >= count:
                break
    return result


def invisible(body, shown, edits, windows, count, res=384, extra_views=()):
    """Reserve LOD budget only on faces with no exterior or window witnesses.

    Ground planes and bounding vertices stay in place. The resulting model
    must still be independently compared to the complete baseline mesh.
    """
    if count <= 0:
        return np.array([], dtype=int)
    mapping, free = free_faces(body.mesh, shown, edits)
    bottom = body.world[:, :, 1].max(axis=1) <= 1.0e-4
    free[bottom] = False
    for axis in range(3):
        for extreme in (np.min, np.max):
            values = extreme(body.world[:, :, axis], axis=1)
            free[np.argwhere(values == extreme(values))[0, 0]] = False
    for window in windows:
        origins, rays = points(window, True)
        first = trace(shown, origins, rays)
        front = front_support(shown, origins, rays, first)
        for hits in (first, front):
            ids = mapping[hits.index[hits.hit]]
            free[ids[ids >= 0]] = False
    faces = shown.indices.reshape(-1, 3)
    use = np.ones(len(faces), bool)
    for az, el in [*CHECK, *extra_views]:
        view = project(shown.position, az, el, res)
        owner, _ = raster(view, faces, use, res)
        ids = mapping[owner[owner >= 0]]
        free[ids[ids >= 0]] = False
    candidates = np.flatnonzero(free)
    # Prefer interior downward-facing triangles and small, enclosed fragments.
    score = body.area[candidates] * (2.0 + body.normal[candidates, 1])
    return candidates[np.argsort(score, kind="stable")[:count]]


def choices(contacts, ceiling=None, compact=False, all_visible=False):
    """Respect a hard budget without charging the main mesh with artificial padding."""
    base = len(contacts.body.tri)

    def select(options):
        best = min(q.declined for q in options)
        usable = [q for q in options if q.declined == best]
        return usable[0], min(usable, key=lambda q: q.cost)

    groups = list(contacts.plan(ceiling is not None or compact or contacts.refine, all_visible))
    options = [select(group) for group in groups]
    picked = [row[int(compact)] for row in options]

    def deviation(item):
        return sum(part.error for part in item.parts)

    if contacts.refine and sum(map(deviation, picked)) >= 1.0e-4:
        # Reversing ownership of a lip can keep both sides exactly even
        # when each local cut passed but accumulated roundoff is too high.
        for i, group in enumerate(groups):
            best = min(group, key=lambda g: (g.declined, deviation(g), g.cost))
            if deviation(best) < deviation(picked[i]) - 1.0e-12:
                picked[i] = best
                options[i] = (best, options[i][1])
    amount = sum(item.cost for item in picked) + base
    if ceiling is not None and amount > ceiling:
        # Change the fewest conflicting pixels per recovered triangle first.
        priority = [(a.score / (a.cost - b.cost), i) for i, (a, b) in enumerate(options) if b.cost < a.cost]
        for _, i in sorted(priority):
            wide, narrow = options[i]
            amount -= wide.cost - narrow.cost
            picked[i] = narrow
            if amount <= ceiling:
                break
    return picked


def finish_lod(binary, mesh, name, stats, indices):
    """Remove only individually reviewed, occluded cut pieces from the far LOD.

    The intermediate mesh and the final mesh are both pinned by digest.
    Exterior coverage, native panes and cutouts are retested in finish_audit.
    """
    from geometry import measure, read_mesh
    from pack import require
    from retopology import verify_corners
    from static_fbx import encode_fbx, parse_fbx
    from surfaces import retain

    count = len(mesh.sizes)
    require(
        name.endswith("_LOD2") and count > 500 and len(indices) == count - 500, "Invalid LOD reserve size"
    )
    require(
        all(type(i) is int and count - stats["inserted"] <= i < count for i in indices)
        and sorted(set(indices)) == indices,
        "Only new cut fragments are eligible",
    )
    xyz = mesh.position[mesh.indices.reshape(-1, 3)[indices]]
    areas = np.linalg.norm(np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]), axis=1) * 0.5
    loss = float(areas.sum())
    require(
        areas.max() < 1.0e-5 and stats["symmetric_error_m2"] + loss < 1.0e-4, "Excessive hidden fragment area"
    )
    keep = np.ones(count, bool)
    keep[indices] = False
    doc, _ = parse_fbx(binary)
    retain(doc.one("Objects").one("Geometry"), keep)
    out = encode_fbx(doc)
    limited = read_mesh(out)
    verify_corners(mesh, limited, keep)
    profile = measure(limited, name)
    require(not profile["flags"] and profile["triangles"] == 500, "Invalid far mesh")
    for k in ("min_m", "max_m"):
        require(np.allclose(limited.info[k], mesh.info[k], atol=1.0e-8, rtol=0), "Bounds changed")
    update = dict(
        stats,
        inserted=stats["inserted"] - len(indices),
        hidden_removed=stats["hidden_removed"] + len(indices),
        hidden_fragment_count=len(indices),
        hidden_fragment_area_m2=loss,
    )
    return out, limited, profile, update
