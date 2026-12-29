"""Independent off-grid silhouettes and front depth on both sides of a surface repair."""

import numpy as np
from numba import njit
from lod import project, raster
from depth_check import oriented, survey, summarize
from retopology import backing
from pack import require


# Distinct from the 0/45 and 22.5 degree design cameras. Bridge sets include
# underside clearance. Sampling is a regression check, never a runtime claim.
def holdouts(bridge=False):
    elevations = [0.0, 6.0, 18.0, 37.0, 59.0, 78.0]
    if bridge:
        elevations += [-9.0, -32.0, -69.0]
    return [(11.25 + a, h) for a in np.arange(0.0, 360.0, 22.5) for h in elevations]


@njit(cache=True)
def compare(old, new, threshold):
    before = lost = added = significant = 0
    highest = 0.0
    for y in range(old.shape[0]):
        for x in range(old.shape[1]):
            a, b = old[y, x], new[y, x]
            if np.isfinite(a):
                before += 1
                if np.isfinite(b):
                    change = abs(a - b)
                    if change > threshold:
                        significant += 1
                    highest = max(highest, change)
                else:
                    lost += 1
            elif np.isfinite(b):
                added += 1
    return before, lost, added, significant, highest


def profile(original, candidate, views, res=384, threshold=0.001):
    faces1, faces2 = [m.indices.reshape(-1, 3) for m in (original, candidate)]
    use1, use2 = [np.ones(len(t), bool) for t in (faces1, faces2)]
    n = len(original.position)
    vertices = np.vstack([original.position, candidate.position])
    measurements = []
    for a, h in views:
        view = project(vertices, a, h, res)
        _, x = raster(view[:n], faces1, use1, res)
        _, y = raster(view[n:], faces2, use2, res)
        measurements.append(compare(x, y, threshold))
    baseline, lost, added, at_depth, delta = np.array(measurements).T
    require(baseline.max() > 0, "No visible body in comparison")
    frac = (lost + added) / np.maximum(1, baseline + added)
    worst = (lost + added + at_depth) / np.maximum(1, baseline + added)
    return dict(
        cameras=len(views),
        resolution=res,
        reference_pixels=int(baseline.sum()),
        lost=int(lost.sum()),
        added=int(added.sum()),
        max_depth_delta_m=float(max(delta)),
        depth_threshold_m=threshold,
        pixels_over_threshold=int(at_depth.sum()),
        worst_camera=list(map(float, views[np.argmax(worst)])),
        min_iou=float(1.0 - frac.max()),
        max_changed_fraction=float(worst.max()),
    )


def inspect(old, new, rgb, windows, bridge=False, res=384):
    views = holdouts(bridge)
    comparison = profile(old, new, views, res)
    pairs = oriented(new)
    table, frames = survey(new, rgb, pairs[:, :2].astype(int), res, views)
    return dict(
        profile=comparison, residual=summarize(pairs, table, frames), support=backing(old, new, windows)
    )
