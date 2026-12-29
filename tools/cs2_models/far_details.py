"""Restore distinctive silhouettes in the limited far budget, before surface partitioning.

Pin the registered body, donor, delivered texture set and result. Retain UVs and
basis vectors on copied faces. Every selection is specified in metres or as an
explicit list on a hash-bound mesh, never by directory order.
"""

import json
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import trimesh

from backing import append
from geometry import measure, read_mesh
from mid_details import graft, pieces, verify_reuse
from object_basis import equal
from pack import require, sha
from static_fbx import encode_fbx, parse_fbx
from surfaces import normal, streams as fbx_streams, topology

PINS = {
    "BondSwiftCloister": {
        "far": "db8b68cf46c89cd016974e82041ff1944af0fde91ca8803ec8a1a5d79d752ea1",
        "main": "0452dbec754ccd91fcc593d302cf74e365500d2bf366ee73f41ed827f85c2c12",
        "maps": "9ed8900a89c55e42a037a97e1c20381de465f51e527bf0d4daeb024de09ab209",
        "output": "258e33fe59638240e9b5c379811932a48272875d6f63378170225433cbdfad3d",
    },
    "CobbGate": {
        "far": "47ca3f3fc88d9d1c21f41c26f57b771ef6ead908ab699f834dc2dcdfe7de636b",
        "main": "90064d3c57133f087b23c3b1fa942046cf51ac64cebb0d74244d7c80f103e702",
        "maps": "f8f0af422ab3cc75d09b7cd8cba8cfb4e6da7020b0852506265f5ece47b62645",
        "output": "dfb00b651f0e98cf0dfd758d3d312186238151371aeacb19492bc27a3b539ec1",
    },
    "GreenHall": {
        "far": "a308a849c020cf2d336744f21ab999010eb7e9506550d2a1272b50cd4b186bd9",
        "main": "1ce5fa77d2ff79bc8bdf9d00f0d104e1ac02ef98b3072ce6a68abf7d5fc18a18",
        "maps": "e86a68ee751042ec4768701c43bd794da62e15990082b7502f4bc4a06c49322b",
        "output": "32c1d43ce39818ff44057ab82e6fc913dfbdcc9f74e4c376ca425b47579e7387",
    },
    "HutchinsonCommons": {
        "far": "9937f8312d4f2017e19dbc9e30f70a3aaae178548f8fc6ea72193f7fd38adece",
        "main": "d9f29a339e8fedf7649ae6cc5366636df6640810dbf9eb58fba9e7b162905cc9",
        "maps": "f8a54d649834b17e9ad43db14b3ed413033dc5cc29ff527b52306436ce1f2760",
        "output": "6ba8a604d8840f91117bca54aad166d61628839974c79a90bcc1d5f8d1e6699a",
    },
    "KellyHall": {
        "far": "1e1dcc0b2f833c5de340a8c8a51d54446b323ad937c679a076679b789854fa18",
        "main": "839aa343d4753bf261aa54b4ff45cd05889e54ef5d3513a0cde51c2d6faff0a6",
        "maps": "76b0c7c8de3e43b2255bf77e2a95992b99e81ef507e8332ecba26de59883ca95",
        "output": "c1e799b2f275aa6c9df61ea79933f5d572208f5e4830c0e3601dff315b698ca7",
    },
}


def components(mesh):
    t, g, q, n, size, _ = pieces(mesh)

    def group(count, h, tolerance=0.01):
        return np.isin(g, q[(n == count) & (abs(size[:, 1] - h) < tolerance)])

    return t, normals0(t), group


def capgeometry(old):
    """Seat the four original tapered heads on the existing octagonal rings."""
    xyz, g, q, n, size, _ = pieces(old)
    normal = normals0(xyz)
    hi = q[(n == 14) & (abs(size[:, 1] - 0.90) < 0.001) & (abs(size[:, 0] - 0.96) < 0.001)]
    lo = q[(n == 28) & (abs(size[:, 1] - 3.0) < 0.001) & (abs(size[:, 0] - 0.86) < 0.001)]
    require(len(lo) == len(hi) == 4, "Tower groups")
    cap = np.isin(g, hi) & (normal[:, 1] > 0.01)
    head = np.isin(g, lo) & (normal[:, 1] > 0.99)
    post = xyz[head].reshape(-1, 3)
    tips = xyz[cap].copy()
    low = tips[:, :, 1] < 18.0
    ring = post[np.argmin(np.linalg.norm(tips[low][:, None, :] - post[None, :, :], axis=2), axis=1)]
    require(
        np.allclose(tips[low][:, 1], 17.5, atol=0.0001)
        and np.allclose(ring[:, 1], 17.6, atol=0.0001)
        and np.allclose(np.linalg.norm((tips[low] - ring)[:, [0, 2]], axis=1), 0.05, atol=0.00001)
        and len(np.unique(ring, axis=0)) == 32
        and len(tips) == 32,
        "Capital seating",
    )
    tips[low] = ring
    uv = old.uv.reshape(-1, 3, 2)[cap]
    return np.isin(g, hi) | head, tips, uv


def normals0(tri):
    return normal(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))


def join_octagons(geo):
    """Join exactly the matching 32 vertices. Verify four separate, closed, positive volumes."""
    xyz, faces = fbx_streams(geo)
    tipfaces = faces[-32:]
    reused = np.unique(faces[:-32]).size
    require(len(xyz) - reused == 36 and tipfaces.min() == reused, "Four crowns")
    before = xyz[:reused]
    delta = np.linalg.norm(xyz[reused:, None, :] - before[None, :, :], axis=2)
    match = delta.min(1) < 1.0e-7
    require(match.sum() == 32 and (delta < 1.0e-7).sum() == 32, "Coincident rim")
    mapping = np.arange(len(xyz))
    mapping[reused:] = np.where(match, delta.argmin(1), reused + np.cumsum(~match) - 1)
    newxyz = np.vstack([before, xyz[reused:][~match]])
    faces = mapping[faces]
    topology(geo, newxyz, faces)
    edges = np.concatenate((faces[:, :2], faces[:, 1:]))
    labels = connected_components(
        coo_matrix((np.ones(len(edges)), edges.T), shape=(len(newxyz), len(newxyz))), directed=False
    )[1]
    groups = labels[faces[:, 0]]
    ids = np.unique(groups[-32:])
    require(len(ids) == 4, "Joined independent towers")
    for j in ids:
        part = trimesh.Trimesh(newxyz, faces[groups == j], process=False)
        require(len(part.faces) == 30 and part.is_volume, "Open tower")


def hutchinson(main, old):
    cut, extra, uv = capgeometry(old)
    t, nn, group = components(main)
    c = t.mean(1)

    def grp(count, h):
        return group(count, h, 0.005)

    slope = grp(24, 5.93) & (nn[:, 0] * (c[:, 0] + 5.79) > 0.5)
    buttress = (abs(c[:, 0] + 5.79) > 17) & (grp(12, 6.05) | grp(12, 4.0))
    edge = buttress & ((nn[:, 0] * (c[:, 0] + 5.79) > 2) | (nn[:, 2] * (c[:, 2] + 31) > 3))
    course = (
        grp(12, 0.26)
        & (np.ptp(t[:, :, 0], axis=1) > 36.0)
        & ((nn[:, 2] * (c[:, 2] + 31) > 2) | (nn[:, 1] > 0.5))
    )
    require((cut.sum(), slope.sum(), edge.sum(), course.sum()) == (80, 16, 32, 12), "Roof selection")
    return cut, slope | edge | course, extra, uv


def cloister(main, old):
    from cloister import screens

    t, nn, group = components(main)
    y = t.mean(1)
    # Four half-ribs at the two ends of the vault, three outward faces apiece.
    add = (
        group(40, 1.79)
        & (np.ptp(t[:, :, 0], axis=1) > 3.0)
        & (abs(y[:, 2] - 0.855) > 6.096)
        & (nn[:, 2] * (y[:, 2] - 0.855) > 1)
    )
    cut = np.zeros(len(old.sizes), bool)
    cut[[20, 108, 202, 266]] = True
    xyz = old.position[old.indices.reshape(-1, 3)[cut]]
    require(add.sum() == 24 and np.allclose(xyz[:, :, 1], 0.1, rtol=0, atol=1.0e-5), "Buried thresholds")
    faces, uv = screens(main)
    return cut, add, faces, uv


def halls(k, mesh):
    """Select both returns of the terminal openings at each of five levels."""
    t, g, q, n, size, _ = pieces(mesh)
    norm = normals0(t)
    x = t[:, :, 0].min(1)
    y = t[:, :, 1].min(1)
    z = t[:, :, 2].mean(1)
    kelly = k == "KellyHall"
    levels = [2.1, 12.8, 9.25, 5.65, 0.35] if kelly else [2.05, 6.15, 10.25, 14.35, 0.4]
    mask = (abs(norm[:, 2]) > 0.99999) & (abs(np.ptp(t[:, :, 0], axis=1) - 0.48) < 0.001)
    pick = np.zeros(len(t), bool)
    for front in [1.0, -1.0]:
        for left in (11.02, (-1.0 if kelly else -2.0)):
            for height in levels:
                faces = (
                    mask & (abs(x - left) < 0.001) & (abs(y - height) < 0.001) & (norm[:, 2] * front > 0.99)
                )
                require(faces.any(), "Missing return")
                best = np.max(z[faces] * front)
                sel = faces & (abs(z * front - best) < 0.001)
                require(sel.sum() == 2, "Incomplete return")
                pick |= sel
    require(pick.sum() == 40, "Return count")
    if not kelly:
        # Green Hall has small corner posts and inward-facing gables.
        columns = np.isin(g, q[(n == 12) & (abs(size[:, 0] - 0.2) < 0.01) & (abs(size[:, 1] - 2.3) < 0.01)])
        keep = columns & (abs(norm[:, 2]) > 0.5) & (norm[:, 2] * (z + 12.8) > 0.01) & (abs(z + 12.8) > 14.0)
        caps = np.isin(g, q[(n == 24) & (abs(size[:, 1] - 6.93) < 0.01)])
        match = (
            caps
            & (abs(norm[:, 0]) > 0.5)
            & (norm[:, 1] > 0.01)
            & (norm[:, 0] * (t[:, :, 0].mean(1) - 4.75) < -1)
        )
        require(keep.sum() == 8 and match.sum() == 16, "Green Hall terminal details")
        pick |= keep | match
    return pick


def select(asset, main, old):
    if asset == "BondSwiftCloister":
        return cloister(main, old)
    if asset == "HutchinsonCommons":
        return hutchinson(main, old)
    if asset == "CobbGate":
        # Octagonal corner towers and original gable courses.
        _, _, group = components(main)
        add = group(28, 2.7) | group(24, 4.53) | group(24, 2.43) | group(12, 0.68)
        require(add.sum() == 232, "Gate geometry")
    else:
        require(asset in {"GreenHall", "KellyHall"}, "No far detail selection")
        add = halls(asset, main)
    return np.zeros(len(old.sizes), bool), add, None, None


def revise(stream, info):
    asset = info["asset"]
    if asset not in PINS:
        return
    stem = asset + "_LOD2"
    pin = PINS[asset]
    maps = {k: v["output_sha256"] for k, v in info["textures"].items() if k.startswith(stem + "_")}
    require(sha(json.dumps(maps, sort_keys=True).encode()) == pin["maps"], "Unexpected far atlas " + asset)
    rows = info["meshes"]
    record = rows[stem]
    for name, key in [(asset, "main"), (stem, "far")]:
        require(sha(stream[name]) == pin[key] == rows[name]["output_sha256"], "Stale geometry " + name)
    main, old = read_mesh(stream[asset]), read_mesh(stream[stem])
    require(equal(main.info, old.info), "Different object frames")
    cut, add, extra, uv = select(asset, main, old)
    keep = ~cut
    doc = parse_fbx(stream[stem])[0]
    geo = doc.one("Objects").one("Geometry")
    source = parse_fbx(stream[asset])[0].one("Objects").one("Geometry")
    graft(geo, source, keep, add)
    if extra is not None:
        local = (extra - old.info["pivot_m"]) @ np.linalg.inv(old.info["world_linear"])
        append(geo, local, uv)
    if asset == "HutchinsonCommons":
        join_octagons(geo)
    binary = encode_fbx(doc)
    require(sha(binary) == pin["output"], "Far detail result drift " + stem)
    candidate = read_mesh(binary)
    details = measure(candidate, stem)
    require(
        not details["flags"] and details["triangles"] <= 500 and equal(old.info, candidate.info),
        "Far geometry or count " + stem,
    )
    verify_reuse(candidate, [(old, keep), (main, add)])
    if extra is not None:
        size = len(extra) * 3
        require(
            np.allclose(
                candidate.position[candidate.indices[-size:]].reshape(-1, 3, 3), extra, atol=1.0e-7, rtol=0
            )
            and np.allclose(candidate.uv[-size:].reshape(-1, 3, 2), uv, atol=1.0e-7, rtol=0),
            "Chart or position",
        )
    record["details"]["far_details"] = dict(
        intermediate_sha256=pin["far"],
        main_sha256=pin["main"],
        retained=int(keep.sum()),
        copied=int(add.sum()),
        constructed=0 if extra is None else len(extra),
    )
    record["changes"].append("restore_" + asset + "_far")
    record.update(after=details, output_sha256=sha(binary))
    stream[stem] = binary
