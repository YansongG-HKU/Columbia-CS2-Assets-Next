"""Orthographic texture transfer. Positive depth is closer to the observer."""

import numpy as np
from numba import njit
from pack import require


def decode(pixels, role):
    a = pixels.astype(np.float32) / 255.0
    if role in ("BaseColor", "Emissive"):
        rgb = a[:, :, :3]
        rgb[:] = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return a


def encode(a, role):
    out = a.copy()
    if role in ("BaseColor", "Emissive"):
        rgb = out[:, :, :3]
        rgb[:] = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
    return np.rint(out * 255).clip(0, 255).astype(np.uint8)


@njit(cache=True)
def _transfer(screen, uv, width, height, bg):
    out = np.empty((height, width, 2), np.float32)
    out[:, :, 0] = bg[0]
    out[:, :, 1] = bg[1]
    depth = np.full((height, width), -np.inf, np.float64)
    for i in range(len(screen)):
        a, b, c = screen[i]
        x, y, z = a
        dx, dy, dz = b - a
        ex, ey, ez = c - a
        area = dx * ey - dy * ex
        if area <= 1.0e-12:
            continue
        lo = max(0, int(np.ceil(min(x, b[0], c[0]))))
        hi = min(width - 1, int(np.floor(max(x, b[0], c[0]))))
        row = max(0, int(np.ceil(min(y, b[1], c[1]))))
        end = min(height - 1, int(np.floor(max(y, b[1], c[1]))))
        for iy in range(row, end + 1):
            for ix in range(lo, hi + 1):
                v = ((ix - x) * ey - (iy - y) * ex) / area
                w = (dx * (iy - y) - dy * (ix - x)) / area
                if v < -1.0e-9 or w < -1.0e-9 or v + w > 1.000000001:
                    continue
                val = z + v * dz + w * ez
                if val > depth[iy, ix]:
                    depth[iy, ix] = val
                    for k in range(2):
                        out[iy, ix, k] = (1 - v - w) * uv[i, 0, k] + v * uv[i, 1, k] + w * uv[i, 2, k]
    return out, (depth != -np.inf).sum()


def project_atlas(screen, uv, width, height, background, factor=4):
    require(screen.shape == (len(uv), 3, 3) and uv.shape == (len(uv), 3, 2), "Triangle charts")
    p = screen.astype(np.float64)
    p[:, :, :2] = p[:, :, :2] * factor - 0.5
    result, count = _transfer(p, uv, width * factor, height * factor, background)
    require(
        count > 0 and np.all(np.isfinite(result)) and result.min() >= 0 and result.max() <= 1,
        "Invalid source projection",
    )
    return result
