"""Hand-reviewed far-distance recipes. Only exact source hashes may use these."""

import numpy as np
from lod import component_ids
from surfaces import edges, retain
from geometry import read_mesh, measure
from static_fbx import encode_fbx
from support import audit_support
from retopology import verify_corners, exterior, check_exterior
from lod import validate
from pack import require
from retopology import replace, verify
from architecture import earl, lillie, low_library, saieh


def mansueto(mesh, maps):
    """Keep the skylight and entrance. Reduce six concentric edge loops to two."""
    groups = component_ids(mesh)
    faces = mesh.indices.reshape(-1, 3)
    xyz = mesh.position[faces]
    uv = mesh.uv.reshape(-1, 3, 2)
    y = xyz[:, :, 1].round(3)
    dome = (groups == 0) & (y.min(1) >= 0.62)
    keep = dome | (groups != 0)
    _, rim, _ = edges(faces[dome])
    require(len(faces) == 1330 and keep.sum() == 202 and len(rim) == 72, "Dome boundary changed")

    def sort_ring(points):
        # Angular coordinates on the long/short axes of the original ellipse.
        angle = np.arctan2((points[:, 2] - 8.72) / 18.288, points[:, 0] / 36.576)
        angle = (angle + 0.002) % (2 * np.pi)
        ix = np.argsort(angle)
        return points[ix], np.r_[angle[ix], angle[ix[0]] + np.pi * 2]

    def strip(outer, inner):
        low, lo = sort_ring(outer)
        high, hi = sort_ring(inner)
        n, k = len(outer), len(inner)
        i = j = 0
        triangles = []
        while i < n or j < k:
            a, b = low[i % n], high[j % k]
            if j >= k or i < n and abs(lo[i + 1] - hi[j]) < abs(hi[j + 1] - lo[i]):
                i += 1
                triangles.append([a, b, low[i % n]])
            else:
                j += 1
                triangles.append([a, b, high[j % k]])
        return np.array(triangles)

    def layer(height):
        ring = np.unique(xyz[(groups == 0)][y[groups == 0] == height], axis=0)
        require(len(ring) == 96, "Unexpected library skirt")
        return sort_ring(ring)[0][np.arange(96) % 4 != 2]

    side = layer(0.15)
    lower = strip(layer(0.0), side)
    upper = strip(side, mesh.position[rim[:, 0]])
    charts = np.vstack(
        [
            np.tile(uv[(groups == 0) & (y.min(1) == base)][:2], (len(part) // 2, 1, 1))
            for base, part in [(0.0, lower), (0.15, upper)]
        ]
    )
    return keep, np.vstack((lower, upper)), charts, {"retained_skylight_faces": int(dome.sum())}


def coplanar(mesh, maps):
    from planar import simplify

    change = simplify(mesh, maps)
    require(change is not None, "No coplanar chart changes")
    return change


RECIPES = {
    "NA_WistarInstituteSiteFitTrial_16x10_LOD2": (
        "7e8bc4fdc5ec23025d56ba7b5a8cee1ee6b3c22aa211d289df566bcaaf27f568",
        None,
    ),
    "SaiehHall_LOD2": ("e283dcb908cf57b193a10c206f3a43bf93bf44536b488e5ec981a5ef521b7ea1", saieh),
    "NA_ColumbiaLowLibrary_13x10_LOD2": (
        "e861a03898192809bd0be2955ab395f80cdfd493b3f5151cb9dcd6f2a7d1143a",
        low_library,
    ),
    "LillieHouse_LOD2": ("2d9620243befc860c1bbf00073f88e82bdc561bd9732ec7ffff19802d0d81562", lillie),
    "NA_EarlHall_3x5_LOD2": ("88d885c292b106c90ab6111b22c35c4a4bccf2c8c945f7b3ac02b2bf0941ff8a", earl),
    "MansuetoLibrary_LOD2": ("ea38ab838266279c5a24b8f9bca0b08f8ab26d4e986dd603ed933d30a351d7b7", mansueto),
    "DAngeloLawLibrary_LOD2": ("aeaeb0c840dd62ae5fa776ca032b3d28a61225d60a17f8023a47e72f2e185e79", coplanar),
    "GatesBlakeHall_LOD2": ("5b1ddc76e4158ff19102de338064d6c72d52c13f98e34fcff4f1efea32b691d9", coplanar),
}


def prepare(doc, mesh, source_id, windows, stem, maps):
    expected, author = RECIPES[stem]
    require(expected == source_id, f"Unreviewed far mesh revision {stem}")
    from pathlib import Path
    from pack import parse

    plans = parse(Path(__file__).with_name("retained-faces.json").read_bytes())
    geo = doc.one("Objects").one("Geometry")
    if author is None:
        # Direct face selection preserves the original UVs, normals and tangents.
        require(
            stem in plans and len(plans[stem]["keep"]) < 320,
            "Wistar must be cheaper than its 320-face mid mesh",
        )
        keep = np.ones(len(mesh.sizes), bool)
        faces = np.empty((0, 3, 3))
        candidate, result, details = mesh, {}, {}
    else:
        keep, faces, charts, details = author(mesh, maps)
        replace(geo, mesh, keep, faces, charts)
        candidate, result = verify(doc, mesh, windows, stem, keep)
        require(
            len(candidate.sizes) == int(keep.sum()) + len(faces) < len(mesh.sizes),
            "Invalid replacement count",
        )
    if stem in plans:
        plan = plans[stem]
        n = len(candidate.sizes)
        require(n == plan["candidates"], "Candidate count drift")
        ids = plan["keep"]
        require(
            0 < len(ids) <= 500 and sorted(set(ids)) == ids and 0 <= ids[0] and ids[-1] < n,
            "Invalid reviewed face set",
        )
        mask = np.zeros(n, bool)
        mask[ids] = True
        # First verify the replacement with all backing intact. Only then may
        # the standard visibility test substitute another unlit opaque wall.
        check = validate(candidate, mask, windows=windows)
        check_exterior(dict(check, worst_advance=0.0))
        supports = [audit_support(candidate, w, mask, maps) for w in windows]
        require(all(s["passed"] for s in supports), "Occlusion regression")
        retain(geo, mask)
        reduced = read_mesh(encode_fbx(doc))
        verify_corners(candidate, reduced, mask)
        require(not measure(reduced, stem)["flags"], "Invalid retained geometry")
        final = exterior(mesh, reduced, windows)
        check_exterior(final)
        final.update(selection=check, window_backing=supports)
        for res, heights, azimuth in [
            (640, (0, 11, 26, 49, 67, 82), np.arange(5, 360, 10)),
            (455, (2, 16, 39, 61, 77), np.arange(2.5, 360, 7.5)),
        ]:
            angles = [(a, h) for h in heights for a in azimuth]
            check = exterior(mesh, reduced, windows, angles, res)
            check_exterior(check)
            final.setdefault("additional_views", []).append(check)
        details.update(before_selection=result, retained_rebuilt=int(mask[int(keep.sum()) :].sum()))
        result = final
        candidate = reduced
        keep[keep] = mask[: int(keep.sum())]
        faces = faces[mask[n - len(faces) :]]
    return candidate, dict(
        method=author.__name__ if author else "retained_surfaces",
        retained=int(keep.sum()),
        added=len(faces),
        triangles=len(candidate.sizes),
        details=details,
        validation=result,
    )
