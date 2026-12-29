"""Source triangle selection with front-facing depth and silhouette controls.

Does not move or interpolate corners. Costs in this module are local engineering
criteria. They are not claims about an in-game LOD switch or visibility.
"""

import cv2
import numpy as np
from numba import njit
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from pack import require


@njit(cache=True)
def raster(pos, face, selected, res, layers=None):
    depth = np.full((res, res), -np.inf, np.float64)
    owner = np.full((res, res), -1, np.int32)
    for i in range(len(face)):
        if not selected[i]:
            continue
        a, b, c = face[i]
        x, y, z = pos[a]
        dx, dy, dz = pos[b, 0] - x, pos[b, 1] - y, pos[b, 2] - z
        ex, ey, ez = pos[c, 0] - x, pos[c, 1] - y, pos[c, 2] - z
        area = dx * ey - dy * ex
        if area <= 1e-12:
            continue
        x0 = max(0, int(np.ceil(min(x, pos[b, 0], pos[c, 0]))))
        x1 = min(res - 1, int(np.floor(max(x, pos[b, 0], pos[c, 0]))))
        y0 = max(0, int(np.ceil(min(y, pos[b, 1], pos[c, 1]))))
        y1 = min(res - 1, int(np.floor(max(y, pos[b, 1], pos[c, 1]))))
        for iy in range(y0, y1 + 1):
            for ix in range(x0, x1 + 1):
                v = ((ix - x) * ey - (iy - y) * ex) / area
                w = (dx * (iy - y) - dy * (ix - x)) / area
                if v >= -1e-9 and w >= -1e-9 and v + w <= 1.000000001:
                    if layers is not None:
                        layers[iy, ix] += 1
                    zz = z + v * dz + w * ez
                    if zz > depth[iy, ix]:
                        depth[iy, ix] = zz
                        owner[iy, ix] = i
    return owner, depth


def project(positions, azimuth, elevation, res, reference=None):
    a, e = np.deg2rad((azimuth, elevation))
    camera = np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])
    horizontal = np.array([np.cos(a), 0.0, -np.sin(a)])
    vertical = np.cross(camera, horizontal)
    matrix = np.stack([horizontal, vertical, camera], axis=1)
    q = positions @ matrix
    uv = q[:, :2]
    frame = uv if reference is None else (reference @ matrix)[:, :2]
    span = np.ptp(frame, axis=0).max()
    uv -= (frame.max(axis=0) + frame.min(axis=0)) / 2
    uv *= (res - 6) / span
    uv += (res - 1) / 2
    return q


def component_ids(m):
    f = m.indices.reshape(-1, 3)
    graph = coo_matrix(
        (np.ones(f.size, np.int8), (m.indices, np.roll(f, 1, axis=1).ravel())), shape=(len(m.position),) * 2
    )
    labels = connected_components(graph, directed=False, return_labels=True)[1]
    return labels[f[:, 0]]


def planar_ids(m):
    """Keep both halves of a panel together when a whole building part is too costly."""
    f = m.indices.reshape(-1, 3)
    xyz = m.position[f]
    nn = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-14)
    edge = np.sort(np.stack((f, np.roll(f, 1, axis=1)), axis=-1), axis=-1).reshape(-1, 2)
    order = np.lexsort(edge.T)
    pairs = np.flatnonzero((edge[order[:-1]] == edge[order[1:]]).all(1))
    left, right = order[pairs] // 3, order[pairs + 1] // 3
    ok = np.einsum("ij,ij->i", nn[left], nn[right]) > 0.999999
    graph = coo_matrix((np.ones(ok.sum(), np.uint8), (left[ok], right[ok])), shape=(len(f), len(f)))
    return connected_components(graph, directed=False)[1]


VIEWS = [(a, h) for h in (0, 25, 55) for a in range(0, 360, 45)] + [(0, 90)]
VERIFY = [(a, h) for h in (0, 17, 42, 70) for a in np.arange(22.5, 360, 45)] + [(0, 90)]
VERIFY += [(a, 0) for a in (0, 90, 180, 270)]
# Narrow passages between wings can be invisible at 45-degree intervals.
CHECK = VERIFY + [(a, h) for h in (0, 9, 34, 62) for a in range(0, 360, 15) if (a, h) not in VERIFY]


def visibility(m, windows, azimuth, elevation, res, layers=None, selected=None, reference=None):
    mesh = m.indices.reshape(-1, 3)
    position = np.vstack([p.position for p in [m, *windows]])
    view = project(position, azimuth, elevation, res, reference)
    if selected is None:
        selected = np.ones(len(mesh), bool)
    owner, depth = raster(view, mesh, selected, res, layers)
    start = len(m.position)
    for win in windows:
        faces = win.indices.reshape(-1, 3)
        _, surface = raster(view[start : start + len(win.position)], faces, np.ones(len(faces), bool), res)
        mask = surface > depth
        owner[mask] = -2
        depth[mask] = surface[mask]
        start += len(win.position)
    return view[: len(m.position)], owner, depth


def score(m, windows=(), res=512, allow_hidden=False):
    require(m.info["axes"][1] == 2 and (m.sizes == 3).all(), "Requires Y-up triangles")
    f = m.indices.reshape(-1, 3)
    hits = np.zeros(len(f))
    border = np.zeros(len(f))
    for a, h in VIEWS:
        view, owner, _ = visibility(m, windows, a, h, res)
        front = owner >= 0
        hits += np.bincount(owner[front], minlength=len(f))
        contour = front & ~(
            np.roll(front, 1, 0) & np.roll(front, -1, 0) & np.roll(front, 1, 1) & np.roll(front, -1, 1)
        )
        border += np.bincount(owner[contour], minlength=len(f))
    locked = np.zeros(len(f), bool)
    stats = []
    for other in windows:
        from support import support_locks

        ids, stat = support_locks(m, other, allow_hidden)
        locked[ids] = True
        stats.append(stat)
    p = m.position[f]
    for axis in range(3):
        for v in (p[:, :, axis].min(), p[:, :, axis].max()):
            ids = np.flatnonzero((p[:, :, axis] == v).any(axis=1))
            locked[ids[np.argmax(hits[ids] + border[ids])]] = True
    # An isolated finial at the upper bound should never be left hanging.
    groups = component_ids(m)
    upper = groups[np.argmax(p[:, :, 1].max(1))]
    part = groups == upper
    if (
        part.sum() <= 96
        and np.ptp(p[part].reshape(-1, 3), axis=0)[[0, 2]].max() < np.ptp(m.position, axis=0).max() * 0.12
    ):
        locked[part] = True
    area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    # A small area term breaks ties on depth-invisible faces. Avoid removing
    # whole prominent components to gain a few more triangles.
    importance = hits + 12 * border + 0.1 * area / max(area.mean(), 1e-12)
    return importance, locked, stats


def choose(m, budget, importance, locks, whole="components"):
    groups = (
        component_ids(m)
        if whole == "components"
        else planar_ids(m)
        if whole == "panels"
        else np.arange(len(locks))
    )
    count = np.bincount(groups)
    value = np.bincount(groups, weights=importance)
    protected = np.bincount(groups, weights=locks) > 0
    left = budget - int(count[protected].sum())
    if left < 0:
        return None
    order = np.argsort(-value / np.maximum(count, 1), kind="stable")
    keep = protected.copy()
    for g in order:
        if not protected[g] and count[g] <= left:
            keep[g] = True
            left -= int(count[g])
    return keep[groups]


def validate(m, selected, res=384, windows=(), repair=None, views=CHECK):
    f = m.indices.reshape(-1, 3)
    iou, visible, depth_change = [], [], []
    max_loss = 0
    kernel = np.ones((5, 5), np.uint8)
    for a, h in views:
        pos, owner, depth = visibility(m, windows, a, h, res)
        front = owner != -1
        if not front.any():
            continue
        changed = (owner >= 0) & ~selected[np.maximum(owner, 0)]
        visible.append(changed.sum() / front.sum())
        if not changed.any():
            iou.append(1.0)
            depth_change.append(0.0)
            continue
        other, after = raster(pos, f, selected, res)
        hidden = owner == -2
        after[hidden] = depth[hidden]
        # Only actual losses inside the old silhouette count. This includes
        # cracks inside long continuous walls that barely change global IoU.
        gap = (owner >= 0) & (other < 0)
        if gap.any():
            inside = cv2.erode(front.astype(np.uint8), kernel) > 0
            lost = inside & gap
            max_loss = max(max_loss, int(lost.sum()))
            if repair is not None:
                repair[owner[lost]] = True
        iou.append(((other >= 0) | hidden).sum() / front.sum())
        depth_change.append((depth[front] - after[front] > 0.15).sum() / front.sum())
    require(bool(iou), "No visible polygons")
    return dict(
        views=len(iou),
        resolution=res,
        max_interior_loss_px=max_loss,
        min_iou=round(float(min(iou)), 7),
        worst_depth_change=round(float(max(depth_change)), 7),
        max_changed=round(float(max(visible)), 7),
        mean_changed=round(float(np.mean(visible)), 7),
    )


def emphasize(m, selected, weights, windows, res=384):
    """Focus a second selection on coverage errors, including narrow rooflines."""
    f = m.indices.reshape(-1, 3)
    extra = np.zeros_like(weights)
    for angle, height in [(a, h) for h in (0, 12, 32, 60) for a in np.arange(0, 360, 30)]:
        pos, owner, depth = visibility(m, windows, angle, height, res)
        visible = owner >= 0
        missing = visible & ~selected[np.maximum(owner, 0)]
        if not missing.any():
            continue
        _, after = raster(pos, f, selected, res)
        delta = depth[missing] - after[missing]
        cost = np.where(np.isfinite(delta), np.where(delta > 0.15, 2.0, 0.2), 16.0)
        extra += np.bincount(owner[missing], weights=cost, minlength=len(weights))
    return weights + extra


def necessary(m, windows, res=384, selected=None):
    """A lone layer inside the original silhouette cannot be dropped in a subset."""
    unique = np.zeros(len(m.sizes), np.int64)
    hit = np.zeros_like(unique)
    kernel = np.ones((5, 5), np.uint8)
    for a, h in CHECK:
        layers = np.zeros((res, res), np.int32)
        _, owner, _ = visibility(m, windows, a, h, res, layers, selected=selected)
        front = owner >= 0
        interior = cv2.erode((owner != -1).astype(np.uint8), kernel) > 0
        solo = front & interior & (layers == 1)
        unique += np.bincount(owner[solo], minlength=len(unique))
        hit += np.bincount(owner[front], minlength=len(hit))
    return unique > 0, hit


def select(m, budget, windows=(), far=False, allow_hidden=False):
    weights, locks, probes = score(m, windows, allow_hidden=allow_hidden)
    fixed = locks.copy()
    stats = {"budget": budget, "protected_faces": int(locks.sum()), "window_backing": probes, "trials": []}
    from support import audit_support

    def acceptable(keep, method, recover=False):
        if keep is None or keep.all() or not keep.any():
            return False
        restore = np.zeros(len(keep), bool)
        validation = validate(m, keep, windows=windows, repair=restore)
        trial = dict(method=method, retained=int(keep.sum()), **validation)
        stats["trials"].append(trial)
        if restore.any():
            trial["exposed_faces"] = int(restore.sum())
            if recover:
                locks[:] |= restore
            return False
        return (
            validation["min_iou"] >= (0.99 if far else 0.995)
            and validation["worst_depth_change"] <= (0.025 if far else 0.01)
            and validation["max_changed"] <= (0.04 if far else 0.02)
        )

    def verified(keep):
        if not windows:
            return True
        for _ in range(3):
            restore = np.zeros(len(keep), bool)
            audit = [audit_support(m, w, keep, allow_hidden, restore) for w in windows]
            stats["trials"][-1]["support"] = audit
            if all(rec["passed"] for rec in audit):
                return True
            if not (restore & ~keep).any():
                return False
            # Under depth ties Embree can choose a different co-located edge.
            # Restore source panels, then repeat the independent ray test.
            keep |= restore
            locks[:] |= restore
            if not acceptable(keep, "restore_support"):
                return False
        return False

    if locks.sum() <= budget:
        for method in ("components", "panels", "faces"):
            keep = choose(m, budget, weights, locks, method)
            if acceptable(keep, method) and verified(keep) and keep.sum() <= budget:
                return keep, stats
        required, hit = necessary(m, windows)
        locks |= required
        stats["one_layer_faces"] = int(required.sum())
        stats["mandatory_faces"] = int(locks.sum())
        weights += hit * 0.22
        if locks.sum() <= budget:
            for attempt in range(6):
                previous = locks.sum()
                keep = choose(m, budget, weights, locks, "faces")
                if acceptable(keep, "coverage", True) and verified(keep) and keep.sum() <= budget:
                    return keep, stats
                if locks.sum() > budget:
                    break
                if locks.sum() == previous:
                    if attempt > 0:
                        break
                    weights = emphasize(m, keep, weights, windows)
    stats["protected_after_coverage"] = int(locks.sum())
    # Keep the best bounded improvement even where the recommended target
    # cannot be attained without holes. The unmet budget stays a review item.
    size = len(locks)
    low = max(budget, int(locks.sum()) - 1)
    high = size
    best = None
    chosen = None
    for _ in range(14):
        if high - low <= (1 if far or size < 2048 else max(2, size // 1000)):
            break
        mid = (low + high) // 2
        keep = choose(m, mid, weights, locks, "faces")
        protected = int(locks.sum())
        if acceptable(keep, "bounded", True):
            high = mid
            best = keep
            chosen = len(stats["trials"]) - 1
        elif locks.sum() == protected:
            low = mid
        else:
            low = max(low, int(locks.sum()) - 1)
            if low >= high:
                break
    if best is not None:
        stats["trials"].append(stats["trials"].pop(chosen))
        if not verified(best):
            best = None
    # Earlier failed subsets may have locked both sides of a redundant
    # cover. Test only removals from an already validated candidate. Each
    # proposal is checked against the original projection and pane rays.
    current = best if best is not None else np.ones(size, bool)
    if 0 < current.sum() - budget <= 36:
        passed = len(stats["trials"]) - 1
        required, hit = necessary(m, windows, selected=current)
        free = np.flatnonzero(current & ~fixed & ~required)
        cost = hit[free] + weights[free] * 0.08
        extra = int(current.sum() - budget)
        for start in range(min(8, len(free) - extra + 1)):
            drop = free[np.argsort(cost, kind="stable")[start : start + extra]]
            proposal = current.copy()
            proposal[drop] = False
            if (
                acceptable(proposal, "remove_redundant_layers")
                and verified(proposal)
                and proposal.sum() <= budget
            ):
                return proposal, stats
        if best is not None and passed >= 0:
            stats["trials"].append(stats["trials"].pop(passed))
    return best, stats
