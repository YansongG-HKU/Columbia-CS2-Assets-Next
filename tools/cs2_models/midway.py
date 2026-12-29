"""Keep the authored party-wall opening to Taft House, including in LOD2.

Reuse the two roof lights, entrance canopy and inside masonry from Main. The
source is the historical 7 October Midway assembly. No new party wall, door
or native window is created. All material samples come from the existing far
palette. Compare both far meshes to Main in exactly the same cameras.
"""

import numpy as np
from scipy.spatial import cKDTree
import shapely

from geometry import read_mesh, measure
from lod import planar_ids, CHECK
from pack import require, sha
from retopology import replace, verify_corners, exterior, backing
from static_fbx import encode_fbx
from support import trace
from surfaces import normal

MAIN = "e6a7ae8f20d38cda48e9b7ae732fc05c07998e03471512d24a31e4ad307a831a"
OLD = "c362de1e2ab1b8781261e0c9e2dcc63de5740e69800321c7f87cace99153280c"
PALETTE = "7a465bd79fea6d8bf259c0051c04eb1ce705c94f67766ab43d322df865eb36b6"


def vectors(tri):
    return normal(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))


def masonry(block):
    flat = np.argmin(np.ptp(block, axis=(0, 1)))
    axes = [k for k in range(3) if k != flat]
    coords = block[:, :, axes]
    shape = shapely.union_all(shapely.polygons(coords))
    # Snap for triangulation only. Return to the exact source corner positions.
    simple = shapely.set_precision(shape, 0.0001).simplify(0.0001, preserve_topology=True)
    triangles = shapely.get_parts(shapely.constrained_delaunay_triangles(simple))
    poly = shapely.get_coordinates(triangles).reshape(-1, 4, 2)[:, :3, :]
    dist, indices = cKDTree(coords.reshape(-1, 2)).query(poly)
    require(dist.max() < 0.00005, "New masonry point")
    faces = block.reshape(-1, 3)[indices]
    flip = (vectors(faces) @ vectors(block)[0]) < 0
    faces[flip] = faces[flip, ::-1]
    require((vectors(faces) @ vectors(block)[0] > 0.99999).all(), "Interior face winding")
    proj = faces[:, :, axes]
    changed = shape.symmetric_difference(shapely.union_all(shapely.polygons(proj))).area
    require(changed < 0.00001, "Opening geometry drift")
    basis = (proj - proj.min((0, 1))) / np.ptp(proj, axis=(0, 1))
    return faces, basis * 0.088 + [0.1045, 0.0067], changed


def shape(main, far):
    p = planar_ids(main)
    q = main.position[main.indices.reshape(-1, 3)]
    chart = far.uv.reshape(-1, 3, 2)
    xyz = []
    maps = []
    changes = []
    for j in [1, 299, 1120, 741, 1348, 2063]:
        faces, uv, difference = masonry(q[p == j])
        xyz.append(faces)
        maps.append(uv)
        changes.append(difference)
    # A solid canopy and its copper ridge were missing in the distant mesh.
    # Keep the source winding and the complete pitched volume, including the
    # short triangular end caps. Use the matching far roof and metal swatches.
    for j in range(2737, 2748):
        part = q[p == j]
        require(len(part) == (1 if j in (2737, 2738) else 2), "Canopy changed")
        coords = np.delete(part, np.argmax(np.abs(vectors(part)[0])), axis=2)
        tile = [0.207 if j <= 2741 else 0.307, 0.008]
        xyz.append(part)
        maps.append((coords - coords.min((0, 1))) / np.ptp(coords, axis=(0, 1)) * 0.082 + tile)

    base = planar_ids(far)
    old = far.position[far.indices.reshape(-1, 3)]
    # Two sides of the same interior footing. Prove the projected areas
    # coincide before removing this opposed pair. The underside stays closed.
    left, right = (old[base == j] for j in (14, 40))

    def wall(block):
        require(np.max(np.abs(block[:, :, 0] - 1.5)) < 0.00001, "Unexpected footing")
        return shapely.union_all(shapely.polygons(block[:, :, [1, 2]]))

    require(
        wall(left).symmetric_difference(wall(right)).area < 0.00001
        and vectors(left)[0] @ vectors(right)[0] < -0.99999,
        "Internal footing mismatch",
    )
    keep = ~np.isin(base, [14, 40])
    # Coalesce the underside and door surround. Retain the exterior UV
    # transform to sub-texel precision, including the doorway corners.
    for ids, amount in (([11, 38], 2), ([152], 8)):
        take = np.isin(base, ids)
        part, uv, difference = masonry(old[take])
        require(len(part) == amount, "Canopy triangle allocation")
        if amount == 8:
            samples = old[take].reshape(-1, 3)
            src = chart[take].reshape(-1, 2)
            design = np.column_stack((samples[:, 1:], np.ones(len(samples))))
            coeff = np.linalg.lstsq(design, src, rcond=None)[0]
            require(np.max(np.abs(design @ coeff - src)) < 1.0e-7, "Door UV transform changed")
            uv = part[:, :, 1:] @ coeff[:2] + coeff[2]
        xyz.append(part)
        maps.append(uv)
        changes.append(difference)
        keep[take] = False
    keep[[38, 160]] = False
    for j in (2504, 2547):
        panel = q[p == j]
        require(
            len(panel) == 2 and np.allclose(np.ptp(panel, axis=(0, 1))[[0, 2]], [4.2, 4.6], atol=0.00001),
            "Skylight shape",
        )
        xyz.append(panel)
        maps.append(chart[[38, 160]])
    # Three roof ridges and three bars on each pane, textured with far metal.
    for j in [2300, 2301, 2605, 2606, 2659, 2660, 2516, 2522, 2528, 2559, 2565, 2571]:
        part = q[p == j]
        require(len(part) == 2, "Ridge or muntin changed")
        xyz.append(part)
        top = part[:, :, [0, 2]]
        maps.append((top - top.min((0, 1))) / np.ptp(top, axis=(0, 1)) * 0.082 + [0.307, 0.008])
    return keep, np.vstack(xyz), np.vstack(maps), sum(changes)


def door(mesh):
    # Nine by nine interior witnesses. The surveyed opening is 1.8 x 2.7 m.
    points = np.array([[-13.0, y, z] for y in np.linspace(0.2, 2.8, 9) for z in np.linspace(-0.85, 0.85, 9)])
    hit = trace(mesh, points, np.tile([1.0, 0.0, 0.0], (len(points), 1)))
    require(
        hit.hit.all() and hit.facing.all() and np.allclose(hit.distance, 0.68, atol=0.00001, rtol=0),
        "Door recess at -12.32 m changed",
    )


def prepare(doc, mesh, digest, windows, stem, maps, main_path):
    raw = main_path.read_bytes()
    require(
        digest == OLD
        and sha(raw) == MAIN
        and sha(maps["BaseColor"].read_bytes()) == PALETTE
        and stem == "MidwayStudios_LOD2"
        and len(windows) == 1,
        "Unexpected Midway input",
    )
    main = read_mesh(raw)
    win = main_path.with_name("MidwayStudios_Win.fbx").read_bytes()
    require(sha(win) == "4fe46c41c50e5f42ab39b7f4116676e6fbaab8d30b00ad8ccf2102232845d567", "Main panes")
    near = [read_mesh(win)]
    keep, faces, charts, delta = shape(main, mesh)
    replace(doc.one("Objects").one("Geometry"), mesh, keep, faces, charts)
    current = read_mesh(encode_fbx(doc))
    verify_corners(mesh, current, keep)
    require(len(current.sizes) == 500 and not measure(current, stem)["flags"], "Rebuilt Midway geometry")
    door(mesh)
    door(current)
    checks = []
    for n, angles in [
        (384, CHECK),
        (640, [(a, h) for h in (0, 11, 26, 49, 67, 82) for a in np.arange(5, 360, 10)]),
        (455, [(a, h) for h in (2, 16, 39, 61, 77) for a in np.arange(2.5, 360, 7.5)]),
    ]:
        old = exterior(main, mesh, windows, angles, n, reference_windows=near)
        new = exterior(main, current, windows, angles, n, reference_windows=near)
        require(
            new["min_iou"] >= 0.97
            and new["min_iou"] > old["min_iou"]
            and new["max_changed"] < old["max_changed"]
            and new["max_interior_loss_px"] <= old["max_interior_loss_px"],
            "Midway profile " + str((old, new)),
        )
        checks.append(dict(original=old, revised=new))
    return current, dict(
        method="midway_roof_and_returns",
        retained=int(keep.sum()),
        added=len(faces),
        triangles=len(current.sizes),
        details=dict(
            main_sha256=MAIN,
            wall_area_delta_m2=delta,
            canopy_faces=20,
            preserved_roof_lights=2,
            original_door_probes=81,
            party_wall="open",
        ),
        validation=dict(views=checks, window_backing=backing(mesh, current, windows)),
    )
