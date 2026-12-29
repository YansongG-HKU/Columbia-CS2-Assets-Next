"""Mesh construction for repeated architectural features, Y up, metres."""

import numpy as np
from pack import require
from lod import component_ids


class Features:
    def __init__(self, mesh):
        self.xyz = mesh.position[mesh.indices.reshape(-1, 3)]
        self.uv = mesh.uv.reshape(-1, 3, 2)
        self.faces = []
        self.charts = []

    def add(self, tri, chart):
        self.faces.append(tri)
        self.charts.append(self.uv[chart] if np.isscalar(chart) else chart)

    def strip(self, low, high, sample):
        require(len(low) == len(high) >= 3, "Profile ring mismatch")
        for i in range(len(low)):
            j = (i + 1) % len(low)
            uv = sample if np.isscalar(sample) else sample[i]
            self.add([low[i], high[i], high[j]], uv)
            self.add([low[i], high[j], low[j]], uv)

    def cap(self, ring, sample, up=True):
        for i in range(1, len(ring) - 1):
            tri = [ring[0], ring[i + 1], ring[i]]
            self.add(tri if up else tri[::-1], sample)

    def lathe(self, x, z, levels, n, sample, cap=False, start=0):
        angles = np.arange(n) * (2 * np.pi / n) + start
        prev = None
        for j, (height, radius) in enumerate(levels):
            ring = np.column_stack(
                (x + np.cos(angles) * radius, np.full(n, height), z + np.sin(angles) * radius)
            )
            if prev is not None:
                self.strip(prev, ring, sample if np.isscalar(sample) else sample[j - 1])
            prev = ring
        if cap:
            self.cap(ring, sample if np.isscalar(sample) else sample[-1])

    def complete(self, keep, **details):
        return keep, np.asarray(self.faces), np.asarray(self.charts), details


def earl(mesh, maps):
    """Retain facade and drum UVs. Rebuild the copper dome, cupola, finial and portico."""
    features = Features(mesh)
    groups = component_ids(mesh)
    xyz = features.xyz
    heights = np.ptp(xyz[:, :, 1], axis=1)
    require(len(groups) == 1708 and (groups == 9).sum() == 316, "Unexpected Earl Hall assembly")
    keep = (groups <= 8) | (groups == 18) | (np.isin(groups, [10, 13]) & (heights > 1.0))
    # Exclude the four down-facing ground caps. All roof fabrics remain.
    keep &= xyz[:, :, 1].max(axis=1) > 0.0001
    # The green patina on the spire is also the swatch used for the cupola.
    features.lathe(
        0,
        -3.45,
        [(22.6, 5.3), (24.014, 5.205), (25.429, 4.63), (26.623, 3.69), (27.503, 2.45), (27.803, 1.738)],
        16,
        488,
    )
    features.lathe(0, -3.45, [(30.4, 1.75), (30.853, 1.75), (31.40, 1.20), (31.747, 0.175)], 16, 488)
    features.lathe(0, -3.45, [(31.74, 0.275), (32.353, 0.08), (33.4, 0.04)], 5, 602, cap=True)
    for x in (-4.2, -1.4, 1.4, 4.2):
        features.lathe(x, 16.1, [(1.599, 0.51), (11.801, 0.465)], 7, 860)
    return features.complete(keep, columns=4, drum_panels=16)


def xprism(profile, left, right, chart, builder):
    # Counterclockwise profile in the YZ plane as seen from positive X.
    lo = np.column_stack((np.full(len(profile), left), profile))
    hi = lo.copy()
    hi[:, 0] = right
    for j in range(len(profile)):
        i = (j + 1) % len(profile)
        builder.add([lo[j], lo[i], hi[i]], chart)
        builder.add([lo[j], hi[i], hi[j]], chart)
    for i in range(1, len(profile) - 1):
        builder.add([lo[0], lo[i + 1], lo[i]], chart)
        builder.add([hi[0], hi[i], hi[i + 1]], chart)


def lillie(mesh, maps):
    """Consolidate the two strings of steps and retain the nine stone treads."""
    b = Features(mesh)
    g = component_ids(mesh)
    keep = ~(((g >= 29) & (g <= 46)) | ((g >= 74) & (g <= 82)) | ((g >= 84) & (g <= 92)))
    for x in (-8.30, -5.70):
        xprism(
            [(0.0, -11.525), (0.851, -11.525), (2.46, -9.525), (2.46, -9.225), (0.0, -9.225)],
            x - 0.18,
            x + 0.18,
            758,
            b,
        )
        # End cap and stone slope above the red brick stringers.
        xprism(
            [(0.841, -11.525), (0.945, -11.525), (2.555, -9.525), (2.4499, -9.525)],
            x - 0.182,
            x + 0.182,
            765,
            b,
        )
        xprism(
            [(2.4499, -9.525), (2.555, -9.525), (2.555, -9.225), (2.4499, -9.225)],
            x - 0.182,
            x + 0.182,
            765,
            b,
        )
    return b.complete(keep, rails=2, treads=9)


def low_library(mesh, maps):
    """Keep the 24 original lower spokes and their UVs. Coarsen only the final 55 cm radius cap."""
    b = Features(mesh)
    g = component_ids(mesh)
    crown = (g == 16) & (b.xyz[:, :, 1].min(1) > 41.0)
    vertices = np.column_stack((b.xyz[crown].reshape(-1, 3), b.uv[crown].reshape(-1, 2)))
    verts = np.unique(vertices, axis=0)
    require(crown.sum() == 70 and len(verts) == 48, "Dome topology or UV seam changed")

    def ring(rows):
        radius = verts[rows]
        angle = (np.arctan2(radius[:, 2] + 9.0, radius[:, 0]) + 0.001) % (2 * np.pi)
        return radius[np.argsort(angle)]

    lower = ring(verts[:, 1] < 42.0)
    upper = ring(verts[:, 1] > 42.0)
    require(len(upper) == len(lower) == 24, "Dome spokes")
    step = 4

    def add(a, b1, c):
        corners = np.array([a, b1, c])
        b.add(corners[:, :3], corners[:, 3:])

    for i in range(24):
        j = (i + 1) % 24
        k = ((i + step // 2) // step * step) % 24
        add(lower[i], upper[k], lower[j])
        if k != ((i + 1 + step // 2) // step * step) % 24:
            add(lower[j], upper[k], upper[(k + step) % 24])
    for i in range(step, 24 - step, step):
        add(upper[0], upper[i + step], upper[i])
    return b.complete(~crown, skirt_spokes=24, cap_spokes=24 // step)


def saieh(mesh, maps):
    """Merge the two courses in the octagonal shaft and simplify its two decks."""
    from cutouts import quad
    from facades import SAIEH

    b = Features(mesh)
    g = component_ids(mesh)
    xyz = b.xyz
    require(len(xyz) == 4257 and (g == 550).sum() == 44, "Tower topology")
    keep = ~np.isin(g, [556, 559, 554, 558])
    walls = (g == 550) & (np.ptp(xyz[:, :, 1], axis=1) > 20)
    keep[walls] = False

    def octagon(pts):
        # Two copies of one source corner differ only by a float32 ulp.
        pts = pts[np.unique(pts.round(4), axis=0, return_index=True)[1]]
        require(len(pts) == 8, "Expected octagonal ring")
        return pts[np.argsort(np.arctan2(pts[:, 2] - 1.485, pts[:, 0] + 7.34))]

    points = np.unique(xyz[walls].reshape(-1, 3), axis=0)
    lo = octagon(points[points[:, 1] < 1])
    hi = octagon(points[points[:, 1] > 45])
    u, v, w, h = SAIEH
    for i in range(8):
        j = (i + 1) % 8
        if np.linalg.norm(lo[j] - lo[i]) > 2:
            chart = np.array([[u + w, v], [u + w, v + h], [u, v + h], [u, v]]) / 1024.0
        else:
            chart = np.array([[0.0236, 0.004], [0.0236, 0.496], [0.004, 0.496], [0.004, 0.004]])
        quad(b, [lo[i], hi[i], hi[j], lo[j]], chart)

    def deck(group, mat, low, high, cap, lower=False):
        pts = np.unique(xyz[g == group].reshape(-1, 3), axis=0)
        a = octagon(pts[pts[:, 1] < pts[:, 1].min() + 0.001])
        a[:, 1] = low
        d = a.copy()
        d[:, 1] = high
        b.strip(a, d, mat)
        b.cap(d, cap)
        if lower:
            b.cap(a, mat, False)

    deck(556, 464, 49.105, 49.78, 473)
    deck(554, 494, 55.384, 55.99, 483, True)
    return b.complete(keep, shafts=1, decks=2, arch_stacks=4)
