"""Restore the open courtyard side of Woodlawn Dining at the 500-triangle far budget.

All panel numbers refer to the pinned, registered Main. The selected profiles
are vertical chords of existing piers. No wall closes the open connection to
the adjoining building. Two planar backing runs match both Main and LOD2_Win.
"""

import numpy as np
import shapely
import trimesh

from assessment import silhouette
from backing import append
from depth_check import oriented
from exposure import area_checks
from geometry import read_mesh, measure
from lod import planar_ids
from mid_details import graft, pieces, verify_reuse
from object_basis import equal
from pack import require, sha
from retopology import exterior
from static_fbx import parse_fbx, encode_fbx
from support import points, trace

NAME = "WoodlawnDining"
FAR = NAME + "_LOD2"
SOURCES = {
    "WoodlawnDining": "a14fd9e3ee26010127ebe5b9ce70b096898f4a74bf54da22f26c5375c8b3cb0e",
    "WoodlawnDining_Win": "ff7b06a313b6c97f16ee56bc4a49be7697df88ffad3b96fcc63143706fb84453",
    "WoodlawnDining_LOD2": "455fdf694ff630344984cde2d9f5575661154c14048d3b62b867c07bc99023ea",
    "WoodlawnDining_LOD2_Win": "aab0bd2bb64660cae8245555a85d69c18fe7c295d249cf817373b24113a6dce6",
}
MAPS = {
    "WoodlawnDining_LOD2_BaseColor.png": "c06d62b8f74d306c1a9b866218034f1e40d44dd0606754eaedcd396b3d01398f",
    "WoodlawnDining_LOD2_ControlMask.png": "074065f07e35265d9695cced0f42844dbb02e5766c4ed185d0a372b2d033b093",
    "WoodlawnDining_LOD2_Emissive.png": "2602bfe73a44abb0c00118802cf1394fdd9b913312348abe33bed4750d1dac0e",
    "WoodlawnDining_LOD2_MaskMap.png": "efe4c9d14133dd1f5dd5c5b4587c4b02c29c0f889e1ef29d7fa6542460d1a92c",
    "WoodlawnDining_LOD2_Normal.png": "593280b008057e98999fc9ff4a79dbeb5c565c2b7da0bda311f61307530dc042",
}
# Whole paired triangles. Prioritise sections visible from the open end and
# oblique views, then freeze the ordinal set rather than refitting at import.
FRAMES = [
    95,
    299,
    311,
    317,
    323,
    329,
    341,
    347,
    371,
    377,
    378,
    383,
    384,
    389,
    390,
    396,
    561,
    568,
    579,
    585,
    591,
    597,
    604,
    609,
    621,
    622,
    627,
    628,
    639,
    640,
    645,
    646,
    657,
    658,
    663,
    664,
    669,
    670,
    788,
    793,
    794,
    805,
    806,
    811,
    812,
    818,
    911,
    912,
    917,
    918,
    929,
    930,
    935,
    936,
    947,
    948,
    953,
    954,
    965,
    966,
    971,
    972,
    977,
    978,
    1036,
    1041,
    1048,
    1065,
    1077,
    1083,
    1102,
    1125,
    1126,
    1131,
    1132,
    1138,
    1668,
    1669,
    1674,
    1675,
    1680,
]
PIERS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 31, 32, 33, 34, 35]


def hidden_caps(old):
    """Only remove caps strictly inside a retained, closed upper rail."""
    xyz, groups, labels, counts, sizes, centres = pieces(old)
    top = labels[(counts == 48) & (np.abs(centres[:, 1] - 5.3) < 0.001)]
    require(len(top) == 1, "Expected one upper railing")
    rail = trimesh.Trimesh(old.position, old.indices.reshape(-1, 3)[groups == top[0]], process=False)
    boxes = rail.split(only_watertight=False, repair=False)
    require(len(boxes) == 4, "Unexpected upper rail geometry")
    hidden = np.zeros(len(xyz), bool)
    for box in boxes:
        require(box.is_volume and len(box.faces) == 12 and len(box.vertices) == 8, "Non-solid rail segment")
        normals = box.face_normals
        plane = np.einsum("ij,ij->i", box.triangles[:, 0], normals)
        require((box.vertices @ normals.T - plane).max() < 2e-6, "Nonconvex rail")
        hidden |= (xyz @ normals.T - plane).max(axis=(1, 2)) < -0.003
    posts = labels[(counts == 12) & (sizes[:, 0] < 0.05) & (sizes[:, 1] > 1) & (sizes[:, 1] < 1.1)]
    require(
        hidden.sum() == 20
        and np.isin(groups[hidden], posts).all()
        and np.all(np.unique(groups[hidden], return_counts=True)[1] == 2)
        and np.ptp(xyz[hidden, :, 1], axis=1).max() < 1.0e-6,
        "Unexpected buried caps",
    )
    return hidden


def outline(xyz, axis):
    return shapely.union_all(shapely.polygons(np.delete(xyz, axis, axis=2)))


def backing_runs(main, old, win):
    """Check the exact window footprints before consolidating their support."""
    faces = old.position[old.indices.reshape(-1, 3)]
    charts = old.uv.reshape(-1, 3, 2)
    remove = np.zeros(len(faces), bool)
    patches = []
    maps = []

    def on(tris, axis, height):
        return np.abs(tris[:, :, axis] - height).max(axis=1) < 0.0001

    for axis, plane, count, front in ((0, 26.747, 175, 186), (2, 41.597, 21, 22)):
        panel = on(faces, axis, plane)
        rear = faces[on(faces, axis, plane - 0.017)].copy()
        require(len(rear) == 2 and panel.sum() == count, "Changed support grouping")
        rear[:, :, axis] = faces[panel][0, 0, axis]
        area = outline(rear, axis)
        for mesh, delta in ((main, -0.02), (win, 0.003)):
            pts = mesh.position[mesh.indices.reshape(-1, 3)]
            run = pts[on(pts, axis, plane + delta)]
            require(
                len(run) == front and outline(run, axis).symmetric_difference(area).area < 1.2e-5,
                "Wall and window footprints differ",
            )
        uv = charts[panel]
        require(
            np.all(uv == uv[0]) and np.allclose(uv[0] * 512, [[18, 491], [21, 491], [21, 494]]),
            "Existing support tile changed",
        )
        patches.extend(rear)
        maps.extend([uv[0], uv[0]])
        remove |= panel
    return remove, patches, maps


def pier_profiles(main):
    """Cut each selected axial profile through the original octagon's extreme points."""
    xyz, groups, labels, counts, _, _ = pieces(main)
    patches, charts = [], []
    tris = [[0, 1, 2], [0, 2, 3]]
    for key in labels[counts == 44]:
        points = xyz[groups == key].reshape(-1, 3)
        high, low = points.max(0), points.min(0)
        require(np.allclose(high - low, [0.32, 4.05, 0.32], atol=0.00001, rtol=0), "Pier section")
        x = (high[0] + low[0]) * 0.5
        if 15 < x < 26 or x > 26.7:
            continue
        axis = 2 if x > 26 else 0
        left = points[np.abs(points[:, axis] - low[axis]) < 1.0e-5]
        right = points[np.abs(points[:, axis] - high[axis]) < 1.0e-5]
        quad = np.stack(
            [
                left[left[:, 1].argmin()],
                right[right[:, 1].argmin()],
                right[right[:, 1].argmax()],
                left[left[:, 1].argmax()],
            ]
        )
        patches.append(quad[tris])
        u = 0.004 + 0.242 * (high[0] - low[0]) / (high[1] - low[1])
        charts.append(np.array([[0.004, 0.004], [u, 0.004], [u, 0.246], [0.004, 0.246]])[tris])
    require(len(patches) == 36, "Unexpected pier count")
    return np.array(patches)[PIERS].reshape(-1, 3, 3), np.array(charts)[PIERS].reshape(-1, 3, 2)


def revise(stream, info):
    if info["asset"] != NAME:
        return
    record = info["meshes"][FAR]
    require(
        all(sha(stream[k]) == h == info["meshes"][k]["output_sha256"] for k, h in SOURCES.items())
        and all(info["textures"][k]["output_sha256"] == h for k, h in MAPS.items()),
        "Unexpected dining inputs",
    )
    main, old, win, near = [read_mesh(stream[k]) for k in (NAME, FAR, FAR + "_Win", NAME + "_Win")]
    require(equal(main.info, old.info), "Incompatible donor")
    remove, backing, tiles = backing_runs(main, old, win)
    caps = hidden_caps(old)
    keep = ~(remove | caps)
    ids = planar_ids(main)
    add = np.isin(ids, FRAMES)
    require(keep.sum() == 284 and add.sum() == 162 and (np.bincount(ids)[FRAMES] == 2).all(), "Frame count")
    piers, charts = pier_profiles(main)
    source = parse_fbx(stream[NAME])[0].one("Objects").one("Geometry")
    doc = parse_fbx(stream[FAR])[0]
    geo = doc.one("Objects").one("Geometry")
    graft(geo, source, keep, add)
    extra = np.vstack([backing, piers])
    uv = np.vstack([tiles, charts])
    append(geo, (extra - old.info["pivot_m"]) @ np.linalg.inv(old.info["world_linear"]), uv)
    raw = encode_fbx(doc)
    candidate = read_mesh(raw)
    verified = measure(candidate, FAR)
    require(
        verified["triangles"] == 500
        and not verified["flags"]
        and equal(old.info, candidate.info)
        and not len(oriented(candidate)),
        "LOD2 count, frame or contact",
    )
    verify_reuse(candidate, [(old, keep), (main, add)])
    require(
        np.allclose(
            candidate.position[candidate.indices[-len(extra) * 3 :]].reshape(-1, 3, 3),
            extra,
            atol=1.0e-7,
            rtol=0,
        )
        and np.allclose(candidate.uv[-len(extra) * 3 :].reshape(-1, 3, 2), uv, atol=1.0e-7, rtol=0),
        "Changed pier or wall corners",
    )
    stats = inspect(main, near, old, candidate, win)
    stats.update(
        intermediate_sha256=sha(stream[FAR]),
        main_sha256=sha(stream[NAME]),
        retained=int(keep.sum()),
        copied_frames=int(add.sum()),
        buried_caps=int(caps.sum()),
        supports_before=int(remove.sum()),
        supports_after=len(backing),
        pier_triangles=len(piers),
    )
    record["details"]["dining_far"] = stats
    record["changes"].append("restore_dining_far")
    stream[FAR] = raw
    record.update(after=verified, output_sha256=sha(raw))


def inspect(main, near, old, candidate, win):
    scenes = []
    for resolution in (256, 384, 512, 640, 768):
        before, after = [silhouette([main, near], [obj, win], resolution) for obj in (old, candidate)]
        require(
            after["min_iou"] > 0.9
            and after["min_iou"] > before["min_iou"]
            and after["mean_iou"] > before["mean_iou"],
            "Dining silhouette regression",
        )
        scenes.append(dict(pixels=resolution, before=before, after=after))
    previous, current = [exterior(main, obj, [win], reference_windows=[near]) for obj in (old, candidate)]
    require(
        current["min_iou"] > 0.9
        and current["min_iou"] > previous["min_iou"]
        and all(current[k] <= previous[k] for k in ("max_changed", "worst_advance", "max_interior_loss_px")),
        "Oblique view regression",
    )
    cover = area_checks(main, candidate, win)
    require(
        cover["additional_m2"] <= 1.0e-6 and not cover["newly_fully_covered_faces"], "New window occlusion"
    )
    rays = points(win, True)
    prior, new = [trace(mesh, *rays) for mesh in (old, candidate)]
    require(
        all(np.all(hit.hit & hit.facing) for hit in (prior, new))
        and np.max(new.distance - prior.distance) < 0.0001
        and np.max(new.distance) < 0.0201,
        "Window backing regression",
    )
    return dict(
        scenes=scenes,
        previous=previous,
        current=current,
        coverage=cover,
        prior=prior.summary(),
        backing=new.summary(),
        nearer=int((prior.distance - new.distance > 0.0001).sum()),
    )
