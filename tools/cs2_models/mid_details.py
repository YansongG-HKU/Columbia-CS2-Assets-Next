"""Restore depth lost at LOD1 on five pinned Chicago exports.

The donor geometry is the repaired Main of the same family. Main and
LOD1 must have the same transforms and sample identical texture files.
All face ordinals refer to SHA-locked, pre-registration FBX streams.
"""

import numpy as np

from assessment import silhouette
from backing import append
from coincidence import intersecting
from geometry import measure, read_mesh
from lod import component_ids, CHECK
from object_basis import equal
from pack import require, sha
from retopology import backing, exterior
from static_fbx import encode_fbx, normalize, parse_fbx
from surfaces import DATA, attribute, direct, normal, retain, streams, topology
from support import points, trace, front_support


PROFILES = {
    "KellyHall": (
        "839aa343d4753bf261aa54b4ff45cd05889e54ef5d3513a0cde51c2d6faff0a6",
        "ca69ad2a12ea6f7c99261e5d91433d73d15f89c07a4c994e97ff37316a2efc94",
    ),
    "BeecherHall": (
        "e884d9d6c1cbc869c0e866cab01f386f956f88a51b0c2df9f4f667759f9329e5",
        "926870c5122b449f468f4d2d6551597f01f366f39287a60c1184645b2e660cde",
    ),
    "RatnerAthletics": (
        "8aba41ca6df0df99a290479a5ff04940a2a373f9bc0ff106f268c87f8f700a89",
        "09b9ec7d8c747238fd7bf439a2efbe5838cdb424eb5a3449e36971124b39898f",
    ),
    "BondSwiftCloister": (
        "0452dbec754ccd91fcc593d302cf74e365500d2bf366ee73f41ed827f85c2c12",
        "3d0fea32b5f00c5c5eeaf20a56bb90fc4b45d9e7befdc6a0024bc1a147bf897b",
    ),
    "WoodlawnDining": (
        "a14fd9e3ee26010127ebe5b9ce70b096898f4a74bf54da22f26c5375c8b3cb0e",
        "609a6ea1b3839d32931e69116c294dd842deb45abbd55093c9a37a5dc4db972c",
    ),
}


def pieces(m):
    """Identify whole disconnected components by dimensions in physical metres."""
    g = component_ids(m)
    order = np.argsort(g)
    identities, starts, n = np.unique(g[order], return_index=True, return_counts=True)
    t = m.position[m.indices.reshape(-1, 3)]
    lo = np.minimum.reduceat(t[order].min(1), starts, axis=0)
    hi = np.maximum.reduceat(t[order].max(1), starts, axis=0)
    size = hi - lo
    size[:, [0, 2]] = np.sort(size[:, [0, 2]], axis=1)
    return t, g, identities, n, size, (lo + hi) * 0.5


def graft(target, source, keep, add):
    """Copy the actual normal, tangent, bitangent and UV for every reused corner."""

    def layout(geo):
        required = {
            "LayerElementNormal",
            "LayerElementTangent",
            "LayerElementBinormal",
            "LayerElementUV",
            "LayerElementMaterial",
        }
        if geo.all("LayerElementSmoothing"):
            smoothing = geo.one("LayerElementSmoothing")
            require(
                smoothing.one("MappingInformationType").get() == "ByPolygon"
                and smoothing.one("ReferenceInformationType").get() == "Direct",
                "Face smoothing",
            )
            required.add("LayerElementSmoothing")
        layers = [n.name for n in geo.children if n.name.startswith("LayerElement")]
        require(len(layers) == len(required) and set(layers) == required, "Unsupported component attributes")
        mat = geo.one("LayerElementMaterial")
        require(
            mat.one("MappingInformationType").get() == "AllSame"
            and mat.one("Materials").array().tolist() == [0],
            "Component material",
        )
        return required

    require(layout(target) == layout(source), "Different face layers")
    retain(target, keep)
    retain(source, add)
    a, left = streams(target)
    b, right = streams(source)
    for name in ["Normal", "Tangent", "Binormal", "UV"]:
        key, w = DATA[name]
        data = np.vstack([attribute(g, name, key, w) for g in (target, source)])
        direct(target, name, key, data)
    if target.all("LayerElementSmoothing"):
        flags = [g.one("LayerElementSmoothing").one("Smoothing") for g in (target, source)]
        flags[0].put(np.concatenate([n.array() for n in flags]))
    topology(target, np.vstack((a, b)), np.vstack((left, right + len(a))))


def restored(asset, m, b):
    t, g, q, n, size, centres = pieces(m)
    dx, dy, dz = size.T
    f, j, ids, count, dim, z = pieces(b)
    keep = np.ones(len(f), bool)
    extra = np.empty((0, 3, 3))
    charts = np.empty((0, 3, 2))
    if asset == "BondSwiftCloister":
        crowns = (n == 12) & (np.abs(dx - 0.58) < 0.001) & (np.abs(dz - 1.15) < 0.001)
        ribbons = (n == 40) & (dz > 6.75) & (dy > 1.79)
        require(crowns.sum() == 48 and ribbons.sum() == 10, "Cloister capstones and arches")
        select = crowns | ribbons
        info = dict(capstones=48, arches=10)
    elif asset == "RatnerAthletics":
        select = (n == 12) & (dy > 4.5) & (dz > 10.0) & (dz < 40.0)
        prior = (count == 8) & (dim[:, 1] > 4.5) & (dim[:, 2] > 10.0) & (dim[:, 2] < 40)
        require(select.sum() == 75 and prior.sum() == 50, "Ratner suspension members")
        keep = ~np.isin(j, ids[prior])
        info = dict(replaced=50, original_members=75)
    else:
        select = (n == 12) & (np.abs(dy - 2.74) < 0.0005) & (np.abs(dx - 0.10) < 0.0005)
        require(select.sum() == 16, "Bay window uprights")
        extra, charts, info = reveals(asset, b)
        info.update(original_uprights=16)
    return keep, np.isin(g, q[select]), extra, charts, info


def verify_reuse(candidate, sources):
    start = 0
    for m, selection in sources:
        rows = np.repeat(selection, 3)
        end = start + int(rows.sum())
        require(
            np.array_equal(candidate.position[candidate.indices[start:end]], m.position[m.indices[rows]])
            and np.array_equal(candidate.normal[start:end], m.normal[rows])
            and np.array_equal(candidate.uv[start:end], m.uv[rows]),
            "Copied corners changed",
        )
        start = end


def reveals(asset, mesh):
    """Give a flat surround its surveyed depth without narrowing its opening."""
    t, g, q, n, size, centre = pieces(mesh)
    dims = np.round(size, 3)
    rings = (n == 8) & (dims[:, 0] < 0.001) & np.isin(dims[:, 2], [1.56, 1.24, 1.242])
    require(rings.sum() == (86 if asset == "KellyHall" else 73), "Unexpected flat surrounds")
    # The returns at these paired openings intersect the diagonal glazing
    # of Kelly's bay. Retain the existing flat surround there on both floors.
    beside = (
        np.isclose(abs(centre[:, 2] - 20.10), 1.6, atol=0.001) & (dims[:, 1] == 2.78)
        if asset == "KellyHall"
        else np.zeros(len(q), bool)
    )
    require((rings & beside).sum() == (8 if asset == "KellyHall" else 0), "Projecting bays")
    extra = []
    charts = []
    for i in q[rings & ~beside]:
        xyz = t[g == i]
        ns = normal(np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]))
        axis = np.rint(ns[0]).astype(int)
        require(abs(axis[1]) == 0 and np.max(abs(ns - axis)) < 1.0e-5, "Window axis")
        mat = np.asarray([axis, [0, 1, 0], np.cross(axis, [0, 1, 0])]).T
        local = xyz @ mat
        mn, mx = local.min((0, 1)), local.max((0, 1))
        lo, hi = mn[1:], mx[1:]
        inner = local.reshape(-1, 3)[:, 1:]
        inner = inner[(inner > lo + 0.01).all(1) & (inner < hi - 0.01).all(1)]
        require(
            len(inner) and np.allclose([inner.min(0) - lo, hi - inner.max(0)], 0.14, rtol=0, atol=0.00002),
            "Moulding width",
        )
        corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
        outer = np.where(corners, hi, lo)
        aperture = np.where(corners, inner.max(0), inner.min(0))

        def loop(arr, x):
            return np.column_stack((np.full(4, x), arr)) @ mat.T

        x = mn[0]
        a, b = loop(outer, x + 0.25), loop(aperture, x + 0.25)
        uv = mesh.uv[(g == i).repeat(3)]
        uvmin, uvmax = uv.min(0), uv.max(0)
        require(np.allclose([uvmin, uvmax], [[0.004, 0.504], [0.246, 0.746]], atol=0.00001), "Stone patch")
        index = [[0, 1, 2], [0, 2, 3]]
        tile = np.where(corners, uvmax, uvmin)
        for u, v in [(a, b), (loop(outer, x), a), (b, loop(aperture, x))]:
            for j in range(4):
                nxt = (j + 1) % 4
                quad = np.array([u[j], u[nxt], v[nxt], v[j]])
                extra.extend(quad[index])
                charts.extend(tile[index])
    return (
        np.asarray(extra),
        np.asarray(charts),
        dict(
            original_fronts=int(rings.sum()),
            extruded=int((rings & ~beside).sum()),
            preserved_flat=int((rings & beside).sum()),
            depth_m=0.25,
        ),
    )


def geometry(asset, raw, previous):
    stem = asset + "_LOD1"
    require((sha(raw), sha(previous)) == PROFILES[asset], "Different Main or LOD1 " + asset)
    m, b = read_mesh(raw), read_mesh(previous)
    require(equal(m.info, b.info), "LOD1 donor basis differs")
    original = parse_fbx(raw)[0]
    source = original.one("Objects").one("Geometry")
    if asset == "WoodlawnDining":
        from colonnade import dining

        keep, extra, charts, info = dining(m, pieces)
        doc = normalize(original, stem)
        geo = source
        retain(geo, keep)
        add = keep
        reused = [(m, keep)]
        kept_prior = 0
    else:
        keep, add, extra, charts, info = restored(asset, m, b)
        doc = parse_fbx(previous)[0]
        geo = doc.one("Objects").one("Geometry")
        graft(geo, source, keep, add)
        reused = [(b, keep), (m, add)]
        kept_prior = int(keep.sum())
    if len(extra):
        xyz = (extra - m.info["pivot_m"]) @ np.linalg.inv(m.info["world_linear"])
        append(geo, xyz, charts)
    binary = encode_fbx(doc)
    candidate = read_mesh(binary)
    after = measure(candidate, stem)
    require(
        not after["flags"] and equal(m.info, candidate.info) and len(candidate.sizes) * 2 < len(m.sizes),
        "LOD1 geometry " + stem + str(after["flags"]),
    )
    verify_reuse(candidate, reused)
    require(len(candidate.sizes) == kept_prior + int(add.sum()) + len(extra), "Component count")
    if len(extra):
        require(
            np.allclose(
                candidate.position[candidate.indices[-len(extra) * 3 :]].reshape(-1, 3, 3),
                extra,
                atol=1.0e-7,
                rtol=0,
            )
            and np.allclose(candidate.uv[-len(extra) * 3 :].reshape(-1, 3, 2), charts, atol=1.0e-7, rtol=0),
            "New corners",
        )
    xyz = candidate.position[candidate.indices.reshape(-1, 3)]
    new_from = kept_prior if kept_prior else int(add.sum())
    pairs = [pair for pair in intersecting(xyz) if pair[1] >= new_from]
    require(not pairs, "New overlapping surfaces " + asset + str(pairs[:2]))
    info.update(
        main_sha256=sha(raw),
        intermediate_sha256=sha(previous),
        retained=kept_prior,
        copied=int(add.sum()),
        rebuilt=len(extra),
        new_coplanar_pairs=0,
    )
    return m, b, candidate, after, binary, info


def screening(asset, main, b, candidate, near, middle):
    from exposure import area_checks

    reference = [main, *near]
    before = silhouette(reference, [b, *middle])
    after = silhouette(reference, [candidate, *middle])
    original = exterior(main, b, middle, CHECK, 384, reference_windows=near)
    revised = exterior(main, candidate, middle, CHECK, 384, reference_windows=near)
    require(
        after["min_iou"] > before["min_iou"]
        and after["mean_iou"] > before["mean_iou"]
        and revised["min_iou"] >= 0.95
        and revised["min_iou"] > original["min_iou"]
        and revised["max_changed"] < original["max_changed"]
        and revised["max_interior_loss_px"] <= original["max_interior_loss_px"],
        "LOD1 quality " + asset,
    )
    result = dict(standard_before=before, standard_after=after, original=original, revised=revised)
    if not middle:
        return result
    window = middle[0]
    # Keep the authored foreground around openings. The old Woodlawn
    # simplification omitted real piers. Compare their occlusion with Main.
    base = main if asset == "WoodlawnDining" else b
    focus = area_checks(base, candidate, window)
    require(
        focus["additional_m2"] <= 1.0e-6 and not focus["newly_fully_covered_faces"],
        "Unexpected new pane occlusion " + asset,
    )
    result["occlusion"] = dict(
        reference="Main" if base is main else "LOD1",
        reference_m2=focus["main_m2"],
        after_m2=focus["far_m2"],
        **{k: v for k, v in focus.items() if k not in ("main_m2", "far_m2")},
    )
    if asset != "WoodlawnDining":
        result["backing"] = backing(b, candidate, middle)
    else:
        o, d = points(window, True)
        # Geometry restored from Main can give a nearer return than the
        # original mid-tier opaque panel. No gap may open behind the pane.
        hits = [front_support(m, o, d, trace(m, o, d)) for m in (b, main, candidate)]
        old, high, hit = hits
        require(
            all(np.all(t.hit) for t in hits)
            and hit.distance.max() < 0.0031
            and (hit.distance - old.distance).max() < 0.0001,
            "Woodlawn support",
        )
        result["backing"] = dict(
            before=old.summary(),
            main=high.summary(),
            after=hit.summary(),
            changed_over_pt1mm=int((np.abs(hit.distance - old.distance) > 0.0001).sum()),
        )
    return result


def restore(stream, info):
    asset = info["asset"]
    if asset not in PROFILES:
        return
    name = asset + "_LOD1"
    for role in ("BaseColor", "Normal", "MaskMap", "ControlMask", "Emissive"):
        items = [info["textures"][stem + "_" + role + ".png"] for stem in (asset, name)]
        require(
            items[0]["path"] == items[1]["path"] and items[0]["output_sha256"] == items[1]["output_sha256"],
            "Copied surfaces would sample a different texture",
        )
    old = stream[name]
    record = info["meshes"][name]
    require(
        sha(old) == record["output_sha256"] and sha(stream[asset]) == info["meshes"][asset]["output_sha256"],
        "Intermediate mesh mismatch",
    )
    m, b, c, after, binary, details = geometry(asset, stream[asset], old)
    near, mid = ([read_mesh(stream[n + "_Win"])] if n + "_Win" in stream else [] for n in (asset, name))
    details["validation"] = screening(asset, m, b, c, near, mid)
    record["changes"].append("restore_mid_relief")
    record["details"]["relief"] = details
    record.update(output_sha256=sha(binary), after=after)
    stream[name] = binary
