"""A direct main-to-far comparison for the two re-authored Columbia LODs."""

import cv2
from PIL import Image
import numpy as np
from backing import append
from geometry import read_mesh, measure
from hall_atlas import geometry, displayed, PREFIX
from hall_geometry import KENT, DONOR, SOURCES, WINDOWS
from lod import CHECK, component_ids, visibility
from pack import require, sha
from panels import expand
from static_fbx import encode_fbx
from support import points, trace
from surfaces import retain


def compare(main, window, old, old_window, new, key):
    """Keep the camera and the main mesh fixed. Include each tier's actual window set.

    A grazing ray can travel several metres between adjacent mullions. Report
    those depth excursions and compare against the shipped LOD2 at each test
    resolution. Use absolute limits on lost wall and roof pixels and outline.
    """
    frame = np.vstack([main.position, window.position])
    structural = np.isin(
        component_ids(main),
        [0, 1, 7, 519, 3149, 3150, 3151, 3152, 3153, 2288, 2289, 2659, 2660]
        if key == KENT
        else [0, 1, 10, 422, 2805, 2806, 2807, 2808, 2809, 2810, 2811, 2812, 2813],
    )
    summary = []
    kernel = np.ones((5, 5), np.uint8)

    def stats(rows):
        m = np.asarray(rows)
        return dict(
            min_iou=round(float(m[:, 0].min()), 7),
            mean_iou=round(float(m[:, 0].mean()), 7),
            max_interior_loss_px=int(m[:, 1].max()),
            max_ornament_loss_px=int(m[:, 2].max()),
            max_changed_at_15cm=round(float(m[:, 3].max()), 7),
            mean_changed_at_15cm=round(float(m[:, 3].mean()), 7),
            p95_changed_at_15cm=round(float(np.percentile(m[:, 3], 95)), 7),
        )

    for res, views in [
        (384, CHECK),
        (640, [(a, h) for h in (0, 11, 26, 49, 67, 82) for a in np.arange(5, 360, 10)]),
        (455, [(a, h) for h in (2, 16, 39, 61, 77) for a in np.arange(2.5, 360, 7.5)]),
    ]:
        before = []
        after = []
        for a, h in views:
            _, owner, depth = visibility(main, [window], a, h, res)
            _, body, _ = visibility(main, [window], a, h, res, selected=structural)
            core = cv2.erode((body != -1).astype(np.uint8), kernel) > 0
            hit = owner != -1
            detail = (cv2.erode(hit.astype(np.uint8), kernel) > 0) & ~core
            for model, panes, values in [(old, old_window, before), (new, window, after)]:
                _, own, d = visibility(model, [panes], a, h, res, reference=frame)
                surf = own != -1
                values.append(
                    (
                        (hit & surf).sum() / (hit | surf).sum(),
                        (core & ~surf).sum(),
                        (detail & ~surf).sum(),
                        (np.abs(depth[hit] - d[hit]) > 0.15).mean(),
                    )
                )
        base, report = stats(before), stats(after)
        require(
            report["min_iou"] >= 0.99
            and report["max_interior_loss_px"] == 0
            and all(report[k] > base[k] for k in ("min_iou", "mean_iou"))
            and all(
                report[k] < base[k]
                for k in ("max_changed_at_15cm", "mean_changed_at_15cm", "p95_changed_at_15cm")
            ),
            f"Source comparison failure {res} {base} -> {report}",
        )
        summary.append(dict(views=len(views), resolution=res, old_lod2=base, **report))
    return dict(summary[0], additional_views=summary[1:])


def prepare(doc, mesh, source_id, windows, stem, maps, *, main_path):
    key = stem.removesuffix("_LOD2")
    raw = main_path.read_bytes()
    old_raw = main_path.with_name(stem + "_Win.fbx").read_bytes()
    require(
        sha(raw) == DONOR[key]
        and source_id == SOURCES[key]
        and sha(old_raw) == WINDOWS[key][0]
        and len(windows) == 1,
        "Unknown hall inputs",
    )
    native = main_path.with_name(key + "_Win.fbx").read_bytes()
    require(
        sha(native) == WINDOWS[key][1] and read_mesh(native).fingerprint() == windows[0].fingerprint(),
        "Wrong master glazing",
    )
    main = read_mesh(raw)
    faces, charts, panels = geometry(main, key)
    geo = doc.one("Objects").one("Geometry")
    local = (faces - mesh.info["pivot_m"]) @ np.linalg.inv(mesh.info["world_linear"])
    append(geo, local, charts)
    retain(geo, np.r_[np.zeros(len(mesh.sizes), bool), np.ones(len(faces), bool)])
    physical = read_mesh(encode_fbx(doc))
    audit = measure(physical, stem)
    require(
        not audit["flags"] and len(physical.sizes) == len(faces) <= 500,
        f"Incorrect hall geometry {audit['flags']}",
    )
    require(
        np.allclose(physical.position[physical.indices], faces.reshape(-1, 3), rtol=0, atol=0.00001)
        and np.allclose(physical.uv, charts.reshape(-1, 2), rtol=0, atol=1.0e-6),
        "Hall FBX attributes drift",
    )
    for field in ("min_m", "max_m"):
        require(
            np.allclose(physical.info[field], main.info[field], rtol=0, atol=0.00001),
            "Far tier does not fit the main envelope",
        )
    with Image.open(maps["BaseColor"]) as im:
        shown = expand(physical, im, panels)
        require(
            shown.fingerprint() == displayed(physical, PREFIX + key, im).fingerprint(),
            "Panel replay mismatch",
        )
    window = windows[0]
    hit = trace(shown, *points(window, True))
    require(hit.hit.all() and hit.facing.all() and hit.distance.max() < 0.0801, "Far wall not behind window")
    from exposure import area_checks

    coverage = area_checks(main, shown, window)
    # At the initial half-metre front check the old relief approximation
    # newly obscured 68.876 m² (Kent) and 60.507 m² (Philosophy). Retain
    # visible frame detail as well as the native openings and room UVs.
    require(
        coverage["newly_fully_covered_faces"] == 0
        and coverage["additional_m2"] < 0.055 * coverage["window_area_m2"]
        and coverage["both_m2"] > 0.4 * coverage["main_m2"],
        "Hall foreground drift " + str(coverage),
    )
    validation = compare(main, window, mesh, read_mesh(old_raw), shown, key)
    validation["pane_foreground"] = coverage
    validation["window_backing"] = [dict(passed=True, after=hit.summary())]
    return physical, dict(
        method=PREFIX + key,
        retained=0,
        added=len(faces),
        triangles=len(faces),
        details=dict(panels=sum(panels.values()), main_sha256=sha(raw), virtual_triangles=len(shown.sizes)),
        validation=validation,
    )
