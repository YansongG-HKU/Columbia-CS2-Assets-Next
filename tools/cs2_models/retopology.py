"""Common release checks for authored replacements. All distances are in world metres."""

import cv2
import numpy as np
from backing import append
from geometry import read_mesh, measure
from lod import CHECK, visibility
from pack import require
from static_fbx import encode_fbx
from support import points, trace, exact_check
from surfaces import retain


def replace(geo, mesh, keep, faces, charts):
    require(len(keep) == len(mesh.sizes) and keep.any(), "Retained face list")
    local = (np.asarray(faces) - mesh.info["pivot_m"]) @ np.linalg.inv(mesh.info["world_linear"])
    retain(geo, keep)
    append(geo, local, np.asarray(charts))


def verify_corners(mesh, candidate, keep):
    mask = keep.repeat(3)
    n = int(mask.sum())
    require(
        np.array_equal(candidate.position[candidate.indices[:n]], mesh.position[mesh.indices[mask]])
        and np.array_equal(candidate.normal[:n], mesh.normal[mask])
        and np.array_equal(candidate.uv[:n], mesh.uv[mask]),
        "Source attributes changed",
    )
    for field in ("min_m", "max_m"):
        require(np.allclose(candidate.info[field], mesh.info[field], atol=1e-5, rtol=0), "Bounds drift")


def exterior(
    original, candidate, windows, angles=CHECK, res=384, structural=None, depth_m=0.15, reference_windows=None
):
    # Hold camera framing fixed to the original, even if the new silhouette
    # has slightly different extrema in an oblique projection.
    base = windows if reference_windows is None else reference_windows
    frame = np.vstack([p.position for p in [original, *base]])
    checks = []
    loss_on_features = []
    kernel = np.ones((5, 5), np.uint8)
    for a, h in angles:
        _, owner, depth = visibility(original, base, a, h, res)
        _, other, after = visibility(candidate, windows, a, h, res, reference=frame)
        front = owner != -1
        surface = other != -1
        if not front.any():
            require(not surface.any(), "A new surface appeared in an empty view")
            continue
        middle = cv2.erode(front.astype(np.uint8), kernel) > 0
        if structural is not None:
            # When separately modelling optional roof ornament, retain the
            # full silhouette/depth tests. A missing building layer behind an
            # ornament still fails, even if the ornament is the nearest face.
            _, solid, _ = visibility(original, base, a, h, res, selected=structural)
            protected = cv2.erode((solid != -1).astype(np.uint8), kernel) > 0
            loss_on_features.append(int((middle & ~surface & ~protected).sum()))
            middle = protected
        delta = depth[front] - after[front]
        checks.append(
            (
                (front & surface).sum() / (front | surface).sum(),
                (delta > depth_m).mean(),
                (delta < -depth_m).mean(),
                (np.abs(delta) > depth_m).mean(),
                (middle & ~surface).sum(),
                (np.abs(delta) > 0.15).mean(),
            )
        )
    require(bool(checks), "Empty projections")
    iou = min(c[0] for c in checks)
    _, recede, advance, changed, holes, at_15cm = np.max(checks, axis=0)
    return dict(
        views=len(checks),
        resolution=res,
        min_iou=round(float(iou), 7),
        worst_depth_change=round(float(recede), 7),
        worst_advance=round(float(advance), 7),
        max_changed=round(float(changed), 7),
        max_interior_loss_px=int(holes),
        **(
            {"depth_limit_m": round(float(depth_m), 6), "max_changed_at_15cm": round(float(at_15cm), 7)}
            if depth_m != 0.15
            else {}
        ),
        **({"max_ornament_loss_px": max(loss_on_features)} if loss_on_features else {}),
    )


def check_exterior(result):
    require(
        result["min_iou"] >= 0.99
        and result["worst_depth_change"] <= 0.025
        and result["worst_advance"] <= 0.025
        and result["max_changed"] <= 0.04
        and result["max_interior_loss_px"] == 0,
        f"Exterior drift {result}",
    )


def paired_hits(mesh, origin, rays, hit, ids):
    """Recast each disputed ray against each side separately, never accepting a single reverse hit."""
    from support import closest_pair
    from backing_evidence import TIE_M

    tri = mesh.position[mesh.indices.reshape(-1, 3)]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    norm = np.linalg.norm(normal, axis=1)
    require((norm > 1e-12).all(), "Invalid support triangle")
    normal /= norm[:, None]
    axes, groups = np.unique(rays[ids], axis=0, return_inverse=True)
    evidence = []
    for k, axis in enumerate(axes):
        rows = ids[groups.ravel() == k]
        dot = normal @ axis
        witnesses = []
        for sign in (1, -1):
            index, depth, facing = closest_pair(tri, dot * sign < -1e-6, origin, rays, rows)
            require(
                (index[1] >= 0).all()
                and (facing[1] == (sign > 0)).all()
                and (np.abs(hit.distance[rows] - depth[1]) <= TIE_M).all(),
                "Missing coincident wall or unequal depth",
            )
            witnesses.append((index[1], depth[1]))
        (front, df), (back, db) = witnesses
        for j, i in enumerate(rows):
            evidence.append(
                dict(
                    probe=int(i),
                    first_front=bool(hit.facing[i]),
                    front=int(front[j]),
                    back=int(back[j]),
                    front_m=float(df[j]),
                    back_m=float(db[j]),
                )
            )
    return sorted(evidence, key=lambda x: x["probe"])


def backing(original, candidate, windows):
    if not windows:
        return {}
    require(len(windows) == 1, "One native window set expected")
    origin, rays = points(windows[0], True)
    old = trace(original, origin, rays)
    new = trace(candidate, origin, rays)
    both = old.hit & new.hit
    check = (old.hit != new.hit) | (old.facing != new.facing)
    check[both] |= np.abs(old.distance[both] - new.distance[both]) > 0.0001
    rows = np.flatnonzero(check)
    if len(rows) and len(rows) * (len(original.sizes) + len(candidate.sizes)) <= 80_000_000:
        for mesh, hit in [(original, old), (candidate, new)]:
            exact_check(mesh, np.ones(len(mesh.sizes), bool), origin, rays, hit, hit, rows)
            hit.numeric_retests += len(rows)
    require(
        np.array_equal(old.hit, new.hit) and np.allclose(old.distance, new.distance, atol=0.0001, rtol=0),
        "Window backing drift",
    )
    support = dict(before=old.summary(), after=new.summary())
    disputed = np.flatnonzero(old.facing != new.facing)
    if len(disputed):
        require(
            len(rows) * (len(original.sizes) + len(candidate.sizes)) <= 80_000_000
            and old.hit[disputed].all(),
            "Unresolved window direction",
        )
        for mesh, hit, report in [(original, old, support["before"]), (candidate, new, support["after"])]:
            report["coincident"] = paired_hits(mesh, origin, rays, hit, disputed)
        from backing_evidence import validate

        require(validate(support, len(origin)) == len(disputed), "Incomplete paired evidence")
    return support


def verify(doc, mesh, windows, stem, keep, angles=CHECK):
    candidate = read_mesh(encode_fbx(doc))
    flags = measure(candidate, stem)["flags"]
    require(not flags, f"Replacement validation {flags}")
    verify_corners(mesh, candidate, keep)
    result = exterior(mesh, candidate, windows, angles)
    check_exterior(result)
    result.update(backing(mesh, candidate, windows))
    return candidate, result
