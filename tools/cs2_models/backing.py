"""Add narrowly scoped supports to demonstrably open opaque panes.

All source faces remain. Supports are recessed, use an unlit, opaque, unpainted
part of the authored atlas and are never exported as another shader submesh.
"""

import numpy as np
from PIL import Image
from pack import require
from surfaces import normal, corner_basis, topology, streams
from support import points, trace, DENSE, exact_check, front_support


def swatch(maps, maximum=85):
    # Work in strips. Requiring a 16x16 connected square also protects the
    # centre from bilinear sampling and the first smaller mip levels.
    import cv2

    with Image.open(maps["BaseColor"]) as im:
        side = im.width
    ok = np.ones((side, side), np.uint8)
    for role, path in maps.items():
        with Image.open(path) as im:
            require(im.size == (side, side), "Window backing map size mismatch")
            for start in range(0, side, 128):
                region = ok[start : start + 128]
                if not region.any():
                    continue
                pixels = np.asarray(im.crop((0, start, side, start + 128)))
                if role == "BaseColor":
                    region &= pixels[:, :, :3].max(2) < maximum
                    if pixels.shape[2] == 4:
                        region &= pixels[:, :, 3] == 255
                elif role in ("ControlMask", "Emissive"):
                    region &= pixels[:, :, :3].max(2) == 0
                elif role == "MaskMap":
                    region &= (pixels[:, :, 0] < 100) & (pixels[:, :, 1] < 100) & (pixels[:, :, 3] < 180)
                elif role == "Normal":
                    region &= (
                        (pixels[:, :, 2] > 247)
                        & (pixels[:, :, 0] >= 115)
                        & (pixels[:, :, 0] < 142)
                        & (pixels[:, :, 1] >= 115)
                        & (pixels[:, :, 1] < 142)
                    )
    ok[:1] = 0
    ok[-1:] = 0
    ok[:, 0] = 0
    ok[:, -1] = 0
    distance = cv2.distanceTransform(ok, cv2.DIST_C, 3)
    row, col = np.unravel_index(distance.argmax(), distance.shape)
    radius = int(distance[row, col])
    stone = {"NA_DodgeHall_9x5_BaseColor.png": 125, "SocialSciencesResearch_LOD2_BaseColor.png": 96}
    if radius < 9 and maximum == 85 and maps["BaseColor"].name in stone:
        # Use each building's unlit stone with the same coverage, alpha,
        # paint, gloss and normal checks when the darkest patch is too small.
        return swatch(maps, stone[maps["BaseColor"].name])
    require(radius >= 9, "No unlit neutral backing swatch")
    center = np.array([col + 0.5, side - row - 0.5])
    return (center + np.array([[-2.0, -2.0], [2.0, -2.0], [-2.0, 2.0]])) / side, radius, maximum


def append(geo, panel, chart):
    local, faces = streams(geo)
    extra, inverse = np.unique(panel.reshape(-1, 3), axis=0, return_inverse=True)
    tri = np.vstack((faces, inverse.reshape(-1, 3) + len(local)))
    uv = np.tile(chart, (len(panel), 1, 1)) if chart.ndim == 2 else chart
    require(uv.shape == (len(panel), 3, 2), "Invalid appended charts")
    normals = normal(np.cross(panel[:, 1] - panel[:, 0], panel[:, 2] - panel[:, 0])).repeat(3, axis=0)
    tangents, binormals = corner_basis(panel, uv, normals)
    elements = {
        "Normal": ("Normals", normals),
        "UV": ("UV", uv.reshape(-1, 2)),
        "Tangent": ("Tangents", tangents),
        "Binormal": ("Binormals", binormals),
    }
    for layer in geo.children:
        if not layer.name.startswith("LayerElement"):
            continue
        key = layer.name.removeprefix("LayerElement")
        mapping = layer.one("MappingInformationType").get()
        ref = layer.one("ReferenceInformationType").get()
        if key == "Material" and mapping == "AllSame":
            continue
        if key == "Smoothing" and mapping == "ByPolygon":
            data = layer.one("Smoothing")
            data.put(np.concatenate((data.array(), np.zeros(len(panel), np.int32))))
            continue
        require(key in elements and mapping == "ByPolygonVertex", "Unexpected attribute " + key)
        name, values = elements[key]
        node = layer.one(name)
        existing = node.array().reshape(-1, values.shape[1])
        if ref == "IndexToDirect":
            indices = layer.one(name + "Index")
            indices.put(np.concatenate((indices.array(), len(existing) + np.arange(len(values)))))
        else:
            require(ref == "Direct" and len(existing) == faces.size, "Unsupported corner data")
        node.put(np.vstack((existing, values)))
    topology(geo, np.vstack((local, extra)), tri)


def locate(mesh, window, maps):
    """A miss or a gap over 3 m is a local review threshold, not a game limit."""
    origin, rays = points(window, True)
    old = trace(mesh, origin, rays)
    visible = front_support(mesh, origin, rays, old)
    bad = (~visible.hit) | (visible.distance > 3.0)
    if not bad.any():
        return None
    index = np.flatnonzero(bad.reshape(-1, len(DENSE)).any(1))
    p = window.position[window.indices.reshape(-1, 3)[index]]
    direction = normal(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]))
    depth = 0.003
    shift = p - depth * direction[:, None, :]
    require(
        (shift >= mesh.position.min(0) - 1e-6).all() and (shift <= mesh.position.max(0) + 1e-6).all(),
        "Panel would expand the building envelope",
    )
    matrix = np.array(mesh.info["world_linear"])
    offset = np.asarray(mesh.info["pivot_m"])
    local = (shift - offset) @ np.linalg.inv(matrix)
    chart, radius, maximum = swatch(maps)
    return (
        local,
        chart,
        dict(
            added_faces=len(index),
            protected_probes=int(bad.sum()),
            offset_m=depth,
            front_only_added_probes=int((bad & old.hit & (old.distance <= 3.0)).sum()),
            chart=chart.tolist(),
            clear_texels=radius,
            swatch_ceiling_exclusive=maximum,
        ),
        origin,
        rays,
        old,
    )


def verify(before, candidate, job):
    panel, _, details, origin, rays, old = job
    n = len(before.indices)
    require(
        np.array_equal(before.position[before.indices], candidate.position[candidate.indices[:n]])
        and np.array_equal(before.normal, candidate.normal[:n])
        and np.array_equal(before.uv, candidate.uv[:n]),
        "Backing disturbed a source face",
    )
    require(candidate.info["triangles"] == before.info["triangles"] + len(panel), "Wrong panel count")
    now = trace(candidate, origin, rays)
    # A coincident seam can pick a different face when the BVH is rebuilt.
    # Recast just the regressions on both full meshes at double precision.
    suspect = np.flatnonzero(old.hit & old.facing & (~now.hit | ~now.facing))
    if len(suspect) and len(suspect) * (len(before.sizes) + len(candidate.sizes)) <= 80_000_000:
        for mesh, hit in ((before, old), (candidate, now)):
            exact_check(mesh, np.ones(len(mesh.sizes), bool), origin, rays, hit, hit, suspect)
            hit.numeric_retests += len(suspect)
        details["panel_recasts"] = int(len(suspect))
    front_before = front_support(before, origin, rays, old)
    front_after = front_support(candidate, origin, rays, now)
    previous = (~front_before.hit) | (front_before.distance > 3.0)
    require(
        (
            front_after.hit[previous]
            & front_after.facing[previous]
            & (front_after.distance[previous] > 0.0001)
            & (front_after.distance[previous] < 0.01)
        ).all(),
        "Open or behind another wall",
    )
    require((front_after.hit & (front_after.distance <= 3.0)).all(), "Missing front-facing backing")
    require(not ((old.hit & old.facing) & (~now.hit | ~now.facing)).any(), "Panel backfacing regression")
    details.update(before=old.summary(), after=now.summary(), front_after=front_after.summary())
    return details
