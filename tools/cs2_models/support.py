"""Independent world-space checks of opaque native pane / wall relationships."""

from dataclasses import dataclass
import numpy as np
from numba import njit
from scipy.spatial import cKDTree
from embreex import rtcore_scene
from embreex.mesh_construction import TriangleMesh
from pack import require

# Seven interior and near-edge witnesses plus a triangular 36-point lattice.
BASIC = [
    [1 / 3] * 3,
    [0.9, 0.05, 0.05],
    [0.05, 0.9, 0.05],
    [0.05, 0.05, 0.9],
    [0.05, 0.475, 0.475],
    [0.475, 0.05, 0.475],
    [0.475, 0.475, 0.05],
]
DENSE = BASIC + [
    [(i + 0.02) / 7.06, (j + 0.02) / 7.06, (7 - i - j + 0.02) / 7.06] for i in range(8) for j in range(8 - i)
]


@dataclass
class Trace:
    index: np.ndarray
    distance: np.ndarray
    facing: np.ndarray
    numeric_retests: int = 0

    @property
    def hit(self):
        return self.index >= 0

    def summary(self):
        hit = self.hit
        dist = self.distance
        return dict(
            probes=len(hit),
            numeric_retests=self.numeric_retests,
            hits=int(hit.sum()),
            within_3m=int(((dist >= -1e-5) & (dist <= 3)).sum()),
            backfaces=int((hit & ~self.facing).sum()),
            max_depth_m=round(float(dist[hit].max()), 6) if hit.any() else None,
        )


def points(window, dense):
    require((window.sizes == 3).all(), "Non-triangle window")
    corners = window.position[window.indices.reshape(-1, 3)]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-16)
    weights = np.array(DENSE if dense else BASIC)
    origins = (weights @ corners).reshape(-1, 3)
    rays = -np.repeat(normal, len(weights), axis=0)
    return origins, rays


def trace(m, origin, direction, selected=None):
    indices = m.indices.reshape(-1, 3)
    ids = np.arange(len(indices)) if selected is None else np.flatnonzero(selected)
    require(len(ids), "Empty support mesh")
    # Normalize to roughly 100 units to keep the float32 ray engine precise.
    shift = m.position.min(axis=0)
    scale = 100.0 / np.linalg.norm(np.ptp(m.position, axis=0))
    caster = rtcore_scene.EmbreeScene()
    TriangleMesh(
        scene=caster,
        vertices=np.ascontiguousarray((m.position - shift) * scale, np.float32),
        indices=np.ascontiguousarray(indices[ids], np.int32),
    )
    faces = np.full(len(origin), -1, np.int32)
    distance = np.full(len(origin), np.inf)
    facing = np.zeros(len(origin), bool)
    grazing = np.zeros(len(origin), bool)
    for i in range(0, len(origin), 65536):
        sl = slice(i, i + 65536)
        h = caster.run(
            np.ascontiguousarray((origin[sl] - shift) * scale, np.float32),
            np.ascontiguousarray(direction[sl], np.float32),
        )
        rows = np.flatnonzero(h >= 0)
        which = ids[h[rows]]
        rows += i
        tri = m.position[indices[which]]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        a = np.einsum("ij,ij->i", tri[:, 0] - origin[rows], n)
        b = np.einsum("ij,ij->i", direction[rows], n)
        ok = np.abs(b) > 1e-16
        good = rows[ok]
        faces[good] = which[ok]
        distance[good] = a[ok] / b[ok]
        facing[good] = b[ok] < 0
        # A float32 intersection with a nearly parallel surface can imply
        # a physically impossible plane crossing after conversion to float64.
        grazing[rows] = np.abs(b) < np.linalg.norm(n, axis=1) * 1e-5
        # The float32 BVH can also snap a ray to the wrong side of a seam.
        # Verify the returned triangle's barycentrics in world-space float64.
        o = origin[good] + distance[good, None] * direction[good] - tri[ok, 0]
        ab = tri[ok, 1] - tri[ok, 0]
        ac = tri[ok, 2] - tri[ok, 0]
        axis = n[ok]
        norm2 = np.einsum("ij,ij->i", axis, axis)
        u = np.einsum("ij,ij->i", np.cross(o, ac), axis)
        v = np.einsum("ij,ij->i", np.cross(ab, o), axis)
        eps = 1e-10 * norm2
        grazing[good] |= (u < -eps) | (v < -eps) | (u + v > norm2 + eps)
    result = Trace(faces, distance, facing)
    suspect = grazing | (distance < 0) | (distance > 3.0)
    if suspect.any():
        rows = np.flatnonzero(suspect)
        if len(rows) * len(ids) > 80_000_000:
            # Recheck all impossible crossings. Ordinary distant hits outside
            # this limit remain reviewable and are still tested by the panel QA.
            rows = np.flatnonzero(
                grazing
                | (distance < 0)
                | (result.hit & (distance > np.linalg.norm(np.ptp(m.position, axis=0))))
            )
        if len(rows):
            valid = np.ones(len(indices), bool) if selected is None else selected
            exact_check(m, valid, origin, direction, result, result, rows)
            result.numeric_retests = len(rows)
    return result


def congruent_backers(m, window):
    """Only recognize near-parallel copies of an opaque window, within 3 cm."""
    f = m.position[m.indices.reshape(-1, 3)]
    p = window.position[window.indices.reshape(-1, 3)]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-16)
    _, ids = cKDTree(f.mean(1)).query(p.mean(1), k=min(3, len(f)))
    ok = np.zeros(len(f), bool)
    for face_id in ids.reshape(len(p), -1).T:
        q = f[face_id]
        depth = np.einsum("ij,ij->i", p.mean(1) - q.mean(1), n)
        delta = q + n[:, None, :] * depth[:, None, None]
        error = np.minimum.reduce([np.abs(np.roll(delta, k, axis=1) - p).max(axis=(1, 2)) for k in range(3)])
        ok[face_id[(depth > 0.0001) & (depth < 0.03) & (error < 0.00012)]] = True
    return ok


def lit_or_cutout(m, hit, origin, rays, maps):
    """Test every bilinear footprint of an alternative wall's sampled UVs."""
    from PIL import Image

    unsafe = ~hit.hit
    rows = np.flatnonzero(hit.hit)
    ids = hit.index[rows]
    f = m.indices.reshape(-1, 3)
    tri = m.position[f[ids]]
    p = origin[rows] + hit.distance[rows, None] * rays[rows]
    a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    n = np.cross(a, b)
    norm = np.maximum((n * n).sum(1), 1e-30)
    du = (np.cross(p - tri[:, 0], b) * n).sum(1) / norm
    dv = (np.cross(a, p - tri[:, 0]) * n).sum(1) / norm
    tuv = m.uv.reshape(-1, 3, 2)[ids]
    uv = tuv[:, 0] + du[:, None] * (tuv[:, 1] - tuv[:, 0]) + dv[:, None] * (tuv[:, 2] - tuv[:, 0])
    for role in ("BaseColor", "Emissive", "ControlMask"):
        with Image.open(maps[role]) as image:
            if role == "BaseColor" and (image.mode == "RGB" or image.getextrema()[3][0] == 255):
                continue
            if role != "BaseColor" and all(high == 0 for _, high in image.getextrema()[:3]):
                continue
            array = np.asarray(image)
            size = image.width
            xy = np.floor((uv * [1, -1] + [0, 1]) * size - 0.5).astype(np.int32)
            for dx in (0, 1):
                for dy in (0, 1):
                    rgb = array[(xy[:, 1] + dy) % size, (xy[:, 0] + dx) % size]
                    unsafe[rows] |= rgb[:, 3] < 128 if role == "BaseColor" else rgb[:, :3].any(1)
    return unsafe


MULTI_WALL = {
    "GatesBlakeHall_LOD2",
    "KellyHall_LOD2",
    "WieboldtHall_LOD2",
    "SwiftHall_LOD2",
    "FosterHall_LOD2",
    "SaiehHall_LOD2",
}


def support_locks(m, window, allow_hidden):
    """Protect backing near each opaque pane. Decide per ray, not per object.

    Some staged models have two or three co-located sets of backing panels.
    Where a second surface has been verified, prefer the surface supporting
    the most panes. Silhouette and post-export ray tests remain mandatory.
    """
    origin, rays = points(window, True)
    hit = trace(m, origin, rays)
    result = hit.summary()
    front = front_support(m, origin, rays, hit)
    reserve = front.index[front.hit & ~hit.facing]
    if len(reserve):
        result["front_reserve"] = int(len(np.unique(reserve)))
    if not allow_hidden:
        return np.unique(np.r_[hit.index[hit.hit], reserve]), result
    raw = congruent_backers(m, window)
    touched = np.bincount(hit.index[hit.hit], minlength=len(raw)) > 0
    optional = raw & touched
    modes = [("duplicate", optional)]
    multiple = m.info["mesh"] in MULTI_WALL and isinstance(allow_hidden, dict)
    if multiple:
        from lod import component_ids

        groups = component_ids(m)
        small = np.bincount(groups)[groups] <= 4
        modes.extend([("all_congruent", raw), ("small_panels", small), ("both", small | raw)])
    options = [hit.index.copy()]
    methods = []
    for label, hide in modes:
        if hide.all() or not hide.any() or any(np.array_equal(hide, h) for h in methods):
            continue
        methods.append(hide)
        affected = hit.hit & hide[hit.index]
        if not affected.any():
            continue
        alt = trace(m, origin[affected], rays[affected], ~hide)
        eligible = (
            alt.hit
            & alt.facing
            & (alt.distance > 0)
            & (alt.distance <= 0.08)
            & (alt.distance >= hit.distance[affected] - 1e-5)
        )
        if isinstance(allow_hidden, dict):
            blocked = lit_or_cutout(m, alt, origin[affected], rays[affected], allow_hidden)
            if label == "duplicate":
                result["alternate_material_conflicts"] = int((eligible & blocked).sum())
            eligible &= ~blocked
        index = np.full_like(hit.index, -1)
        index[np.flatnonzero(affected)[eligible]] = alt.index[eligible]
        options.append(index)
    chosen = options[0].copy()
    if multiple:
        # One vote per ray/triangle combination. A sentinel at -1 gets no votes.
        counts = np.zeros(len(raw) + 1, np.int64)
        for i, idx in enumerate(options):
            active = idx >= 0
            for other in options[:i]:
                active &= other != idx
            counts[:-1] += np.bincount(idx[active], minlength=len(raw))
        for other in options[1:]:
            prefer = counts[other] > counts[chosen]
            chosen[prefer] = other[prefer]
        result["wall_searches"] = len(options) - 1
    elif len(options) > 1:
        use = options[1] >= 0
        chosen[use] = options[1][use]
    if len(options) > 1:
        result.update(
            duplicate_panes=int(optional.sum()), alternate_wall_probes=int((chosen != hit.index).sum())
        )
    return np.unique(np.r_[chosen[chosen >= 0], reserve]), result


@njit(cache=True)
def closest_pair(t, selected, origins, directions, ids):
    """Independent scalar ray test in float64 with stable ties on common edges."""
    indices = np.full((2, len(ids)), -1, np.int32)
    depth = np.full((2, len(ids)), np.inf, np.float64)
    facing = np.zeros((2, len(ids)), np.bool_)
    for k, row in enumerate(ids):
        dx, dy, dz = directions[row]
        ox, oy, oz = origins[row]
        for j in range(len(t)):
            ax, ay, az = t[j, 0]
            ux, uy, uz = t[j, 1, 0] - ax, t[j, 1, 1] - ay, t[j, 1, 2] - az
            vx, vy, vz = t[j, 2, 0] - ax, t[j, 2, 1] - ay, t[j, 2, 2] - az
            px, py, pz = dy * vz - dz * vy, dz * vx - dx * vz, dx * vy - dy * vx
            det = ux * px + uy * py + uz * pz
            if abs(det) <= 1e-16:
                continue
            bx, by, bz = ox - ax, oy - ay, oz - az
            x = (bx * px + by * py + bz * pz) / det
            if x < -1e-10 or x > 1.0000000001:
                continue
            qx, qy, qz = by * uz - bz * uy, bz * ux - bx * uz, bx * uy - by * ux
            y = (dx * qx + dy * qy + dz * qz) / det
            if y < -1e-10 or x + y > 1.0000000001:
                continue
            distance = (vx * qx + vy * qy + vz * qz) / det
            if distance < 0:
                continue
            for stage in range(2):
                if (stage == 0 or selected[j]) and distance < depth[stage, k]:
                    indices[stage, k] = j
                    depth[stage, k] = distance
                    facing[stage, k] = det > 0
    return indices, depth, facing


def exact_check(m, selected, origins, rays, old, new, ids):
    tri = m.position[m.indices.reshape(-1, 3)]
    index, depth, facing = closest_pair(tri, selected, origins, rays, ids)
    for i, data in enumerate((old, new)):
        data.index[ids] = index[i]
        data.distance[ids] = depth[i]
        data.facing[ids] = facing[i]


def audit_support(m, window, selected, allow_hidden=False, restore=None, baseline=None):
    """A second independent cast on the reduced geometry, not a replay of IDs."""
    origins, rays = points(window, True)
    reference = m if baseline is None else baseline
    require(baseline is None or restore is None, "Cannot restore faces across different topologies")
    old = trace(reference, origins, rays)
    new = trace(m, origins, rays, selected)
    both = old.hit & new.hit
    ambiguities = (old.hit & ~new.hit) | (old.hit & old.facing & ~new.facing)
    same = both & selected[old.index] if baseline is None else both & (new.distance > 0.0801)
    ambiguities[same] |= np.abs(new.distance[same] - old.distance[same]) > 1e-4
    rechecked = 0
    if ambiguities.any() and ambiguities.sum() * len(selected) < 50_000_000:
        rechecked = int(ambiguities.sum())
        rows = np.flatnonzero(ambiguities)
        if baseline is None:
            exact_check(m, selected, origins, rays, old, new, rows)
        else:
            exact_check(reference, np.ones(len(reference.sizes), bool), origins, rays, old, old, rows)
            exact_check(m, selected, origins, rays, new, new, rows)
        both = old.hit & new.hit
    delta = np.zeros(len(old.hit))
    delta[both] = new.distance[both] - old.distance[both]
    different = both & (np.abs(delta) > 1e-4)
    lost = int((old.hit & ~new.hit).sum())
    wrong = int((old.hit & old.facing & ~new.facing).sum())
    # Saieh Hall has two offset courses of brickwork. Permit only its
    # reviewed second wall, measured 95 mm behind some panes.
    limit = 0.0952 if m.info["mesh"] == "SaiehHall_LOD2" else 0.0801
    allowed = (new.distance <= limit) & new.facing if allow_hidden else np.zeros(len(both), bool)
    if isinstance(allow_hidden, dict) and different.any():
        invalid = lit_or_cutout(m, new, origins, rays, allow_hidden)
        allowed &= ~invalid
    critical = (different & ~allowed) | (old.hit & ~new.hit) | (old.hit & old.facing & ~new.facing)
    if restore is not None and critical.any():
        restore[old.index[critical]] = True
    previous_front = front_support(reference, origins, rays, old)
    reduced_front = front_support(m, origins, rays, new, selected)
    unbacked = (
        previous_front.hit
        & (previous_front.distance <= 3.0)
        & (~reduced_front.hit | (reduced_front.distance > 3.0))
    )
    if restore is not None and unbacked.any():
        restore[previous_front.index[unbacked]] = True
    missing_front = int(unbacked.sum())
    violation = int((different & ~allowed).sum())
    return dict(
        before=old.summary(),
        after=new.summary(),
        float64_checks=rechecked,
        lost=lost,
        changed=int(different.sum()),
        new_backfaces=wrong,
        alternative_depth_limit_m=limit if allow_hidden else None,
        excessive_depth=violation,
        lost_front_support=missing_front,
        passed=not (lost or wrong or violation or missing_front),
    )


def front_support(mesh, origin, direction, nearest, selected=None):
    """Check geometric one-sided support behind panes where the first hit is reversed.

    Exclude grazing planes from fallback occluders. Grouping almost parallel
    rays is conservative. The dot margin exceeds the direction rounding error.
    """
    rows = np.flatnonzero(nearest.hit & ~nearest.facing)
    if not len(rows):
        return nearest
    t = mesh.position[mesh.indices.reshape(-1, 3)]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1.0e-30)
    result = Trace(
        nearest.index.copy(), nearest.distance.copy(), nearest.facing.copy(), nearest.numeric_retests
    )
    result.index[rows] = -1
    result.distance[rows] = np.inf
    directions, inverse = np.unique(direction[rows].round(6), axis=0, return_inverse=True)
    for k, q in enumerate(directions):
        ids = rows[inverse.ravel() == k]
        valid = n @ q < -1.0e-6
        if selected is not None:
            valid &= selected
        if not valid.any():
            continue
        check = trace(mesh, origin[ids], direction[ids], valid)
        require(check.facing[check.hit].all(), "Inconsistent front-only cast")
        result.index[ids] = check.index
        result.distance[ids] = check.distance
        result.facing[ids] = check.facing
        result.numeric_retests += check.numeric_retests
    return result
