"""Convert an exact static model into a separate, portable CS2 input candidate."""

import numpy as np
from geometry import read_mesh, measure
from static_fbx import parse_fbx, normalize, encode_fbx, SUB
from rooms import repack, put_uv
from surfaces import retain, thicken, streams
from pack import require, sha
from surfaces import reframe


def repair_normals(geo, m):
    require((m.sizes == 3).all(), "Non-triangle normals")
    verts, tri = streams(geo)
    normal = geo.one("LayerElementNormal")
    require(normal.one("MappingInformationType").get() == "ByPolygonVertex", "Normal mapping")
    array = normal.one("Normals").array().reshape(-1, 3)
    idx = normal.all("NormalsIndex")
    values = (array[idx[0].array()] if idx else array).copy()
    positions = verts[tri]
    face = np.cross(positions[:, 1] - positions[:, 0], positions[:, 2] - positions[:, 0])
    face /= np.maximum(np.linalg.norm(face, axis=1, keepdims=True), 1e-16)
    face = np.repeat(face, 3, axis=0)
    points = (values * face).sum(1)
    # Localized fallback only. Never infer outward winding or flip triangles.
    bad = (points.reshape(-1, 3).mean(1) < -1e-7).repeat(3) | (np.linalg.norm(values, axis=1) < 1e-10)
    if geo.all("LayerElementTangent") or geo.all("LayerElementBinormal"):
        arrays = []
        for tag in ("Tangent", "Binormal"):
            layer = geo.one("LayerElement" + tag)
            require(
                layer.one("MappingInformationType").get() == "ByPolygonVertex"
                and layer.one("ReferenceInformationType").get() == "Direct",
                "Tangent layout",
            )
            node = layer.one(tag + "s")
            arrays.append((node, node.array().reshape(-1, 3).copy()))
        p = positions
        uv = m.uv.reshape(-1, 3, 2)
        du, dv = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
        det = du[:, 0] * dv[:, 1] - dv[:, 0] * du[:, 1]
        require((np.abs(det.repeat(3)[bad]) > 1e-16).all(), "Degenerate tangent space")
        e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        tangent = (e1 * dv[:, 1, None] - e2 * du[:, 1, None]) * np.sign(det)[:, None]
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-16)
        tangent = tangent.repeat(3, axis=0)
        binormal = np.cross(face, tangent) * np.sign(det).repeat(3)[:, None]
        for (node, data), replacement in zip(arrays, (tangent, binormal)):
            data[bad] = replacement[bad]
            node.put(data)
    values[bad] = face[bad]
    if idx:
        values, inverse = np.unique(values, axis=0, return_inverse=True)
        idx[0].put(inverse)
    normal.one("Normals").put(values)
    return int(bad.sum())


def narrow_fragments(mesh, key):
    """Reject sub-10-micron Boolean residue subject to world and UV area tests."""
    from geometry import area_uv

    tris = mesh.triangles()
    x = mesh.position[mesh.indices[tris]]
    double = np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1)
    longest = np.linalg.norm(x - np.roll(x, 1, axis=1), axis=2).max(1)
    micro = double < 0.00001 * longest
    if not micro.any():
        return None, {}
    mapped = np.abs(area_uv(mesh.uv[tris]))
    world_loss = float(double[micro].sum() / double.sum())
    uv_loss = float(mapped[micro].sum() / mapped.sum())
    require(max(world_loss, uv_loss) < 1.0e-6, "Fragments exceed area tolerance")
    return ~micro, {
        key: int(micro.sum()),
        "removed_world_fraction": world_loss,
        "removed_uv_fraction": uv_loss,
    }


SAIEH = {
    "SaiehHall": ("04bc53f4d0da9369e409a20aea0ee51ad1ed4ce26a2fbe81a85c0abf83ede485", 32),
    "SaiehHall_LOD1": ("09749ff074607a685560a5b4b7d8d1d152547d9c84539363122fcf36c972cca4", 9),
    "SaiehHall_LOD2_Win": ("b1cee3d54e74a4ef82b31849924c5422f2b144531beb54856ff31a9be7315526", 0),
}


def split_window_tip(geo, mesh):
    """Split one fan at a UV seam to preserve custom normals through Blender import."""
    from surfaces import topology

    pos, tri = streams(geo)
    require(
        np.array_equal(np.flatnonzero((tri == 3703).any(1)), [2827, 2828])
        and np.array_equal(tri[2827:2829], [[3703, 3581, 3583], [3703, 3583, 3587]])
        and not np.array_equal(mesh.uv[3 * 2827], mesh.uv[3 * 2828]),
        "Unexpected Saieh window seam",
    )
    tri[2828, 0] = len(pos)
    topology(geo, np.vstack((pos, pos[3703])), tri)


def convert(
    raw,
    stem,
    maps=None,
    budget=None,
    windows=(),
    far=False,
    palette=None,
    *,
    source_maps=None,
    main_path=None,
):
    doc, version = parse_fbx(raw)
    m = read_mesh(raw)
    before = measure(m, stem)
    changes = []
    issues = []
    if version != 7500:
        require(version <= 7500, "Newer FBX, no automatic downgrade")
        changes.append("reserialize_7500")
    if before["textures"] or before["videos"]:
        changes.append("remove_preview_links")
    if "internal_name" in before["flags"] or "material" in before["flags"]:
        changes.append("align_names_and_material")
    normalize(doc, stem)
    start = encode_fbx(doc)
    check = read_mesh(start)
    require(check.fingerprint() == m.fingerprint(), "Normalization changed evaluated mesh")
    require(not check.info["textures"] and not check.info["videos"], "Unexpected FBX media")
    require(check.info["materials"] == ([] if SUB.search(stem) else [stem + "_Mtl"]), "Material assignment")
    geometry = doc.one("Objects").one("Geometry")
    target = None
    layout = {}
    if (m.sizes != 3).any():
        from surfaces import triangulate

        require(not SUB.search(stem), "Shader polygons require explicit review")
        corners = triangulate(geometry, m)
        start = encode_fbx(doc)
        split = read_mesh(start)
        require(
            (split.sizes == 3).all()
            and split.info["triangles"] == before["triangles"]
            and np.array_equal(split.position, m.position)
            and np.array_equal(split.indices, m.indices[corners])
            and np.array_equal(split.normal, m.normal[corners])
            and np.array_equal(split.uv, m.uv[corners]),
            "Triangulation changed source attributes",
        )
        layout["source_quads"] = int((m.sizes == 4).sum())
        changes.append("split_quads")
        m = split
    if stem.endswith("_Gls") and before.get("boundary_edges"):
        try:
            trial = parse_fbx(start)[0]
            thickness, projection = thicken(trial.one("Objects").one("Geometry"), m, stem)
            candidate = read_mesh(encode_fbx(trial))
            report = measure(candidate, stem)
            require(not report["flags"], f"Shell validation {report['flags']}")
            require(
                np.array_equal(
                    candidate.position[candidate.indices[: len(m.indices)]], m.position[m.indices]
                ),
                "Moved outer glass",
            )
            layout["extrude_m"] = thickness
            layout["sheet_uv"] = projection
            changes.extend(["closed_glass", "metric_shader_uv"])
            doc = trial
            geometry = doc.one("Objects").one("Geometry")
        except ValueError as e:
            issues.append("glass_review: " + str(e))
    if "extrude_m" not in layout:
        if before["zero_uv"] and not SUB.search(stem) and palette is not None:
            details = palette.expand(geometry, m)
            if details:
                layout.update(details)
                changes.append("flat_swatch_uv")
        if stem.endswith("_Win") and set(before["flags"]) & {
            "overlap",
            "downward_v",
            "room_crossings",
            "zero_uv",
        }:
            try:
                uv, affected = repack(m)
                put_uv(geometry, uv)
                layout["repacked_window_faces"] = affected
                layout["max_uv_shift"] = float(np.abs(uv.reshape(-1, 2) - m.uv).max())
                changes.append("native_room_uv")
            except ValueError as e:
                issues.append("room_review: " + str(e))
        if stem.endswith(("_Gls", "_Gra", "_Wat")):
            from sheet_uv import unwrap

            uv, info = unwrap(m, stem, force=bool(before["zero_uv"] or before.get("overlap")))
            if info:
                put_uv(geometry, uv)
                layout["sheet_uv"] = info
                changes.append("metric_shader_uv")
        if before["reversed_normals"] or before["zero_normals"]:
            try:
                amount = repair_normals(geometry, m)
                if amount:
                    layout["reoriented_corners"] = amount
                    changes.append("align_shading_normals")
            except ValueError as e:
                issues.append("normal_review: " + str(e))
        base = encode_fbx(doc)
        checked = read_mesh(base)
        require(
            np.array_equal(m.position, checked.position) and np.array_equal(m.indices, checked.indices),
            "Unexpected geometry change during attribute repair",
        )
        framed = reframe(geometry, m, checked)
        if framed:
            layout["updated_tangent_faces"] = framed
            changes.append("update_tangent_basis")
            base = encode_fbx(doc)
            require(read_mesh(base).fingerprint() == checked.fingerprint(), "Tangent update drift")
        if before["duplicate"] and not SUB.search(stem):
            from surfaces import equivalent_faces

            repeated = equivalent_faces(geometry, checked)
            if repeated.any():
                previous = checked
                retain(geometry, ~repeated)
                base = encode_fbx(doc)
                checked = read_mesh(base)
                corners = np.repeat(~repeated, 3)
                require(
                    np.array_equal(
                        previous.position[previous.indices[corners]], checked.position[checked.indices]
                    )
                    and np.array_equal(previous.normal[corners], checked.normal)
                    and np.array_equal(previous.uv[corners], checked.uv),
                    "Duplicate removal altered corners",
                )
                layout["removed_duplicates"] = int(repeated.sum())
                changes.append("remove_matching_duplicates")
        if windows and maps:
            from backing import append, locate, verify

            try:
                require(len(windows) == 1, "Multiple native window shaders")
                job = locate(checked, windows[0], source_maps or maps)
                if job is not None:
                    trial = parse_fbx(base)[0]
                    append(trial.one("Objects").one("Geometry"), job[0], job[1])
                    output = encode_fbx(trial)
                    candidate = read_mesh(output)
                    details = verify(checked, candidate, job)
                    test = measure(candidate, stem)
                    require(
                        test["duplicate"] == before["duplicate"] - layout.get("removed_duplicates", 0)
                        and test["degenerate"] == before["degenerate"]
                        and test["reversed_normals"] <= before["reversed_normals"],
                        "Invalid backing",
                    )
                    layout["window_support"] = details
                    changes.append("recessed_window_support")
                    doc, base, checked = trial, output, candidate
            except ValueError as e:
                issues.append("window_support_review: " + str(e))
        if stem == "NA_StPaulsChapelTrial_4x6_LOD2" and budget == 500:
            from chapel_lod import build

            layout["chapel_lod"] = build(doc, checked, sha(raw), windows, stem)
            changes.append("chapel_retopology")
            target = "authored"
        elif far and budget == 500:
            from far import RECIPES, prepare
            from cutouts import SOURCES

            has_bake = stem.endswith("_LOD2") and stem[:-5] in SOURCES
            if has_bake:
                from cutouts import prepare
            from quadrangle import CHARTS

            if stem.removesuffix("_LOD2") in CHARTS:
                from quadrangle import prepare

                has_bake = True
            from projected import SOURCES as PROJECTED

            extra = {}
            if stem.removesuffix("_LOD2") in PROJECTED:
                extra["main_path"] = main_path
                from projected import prepare

                has_bake = True
            from hall_geometry import SOURCES as HALLS

            if stem.removesuffix("_LOD2") in HALLS:
                from hall_validation import prepare

                extra["main_path"] = main_path
                has_bake = True
            if stem == "MidwayStudios_LOD2":
                from midway import prepare

                extra["main_path"] = main_path
                has_bake = True
            if stem in RECIPES or has_bake:
                checked, layout["far_rebuild"] = prepare(doc, checked, sha(raw), windows, stem, maps, **extra)
                base = encode_fbx(doc)
                changes.append("far_retopology")
                target = "authored"
        if budget is not None and checked.info["triangles"] > budget and "chapel_lod" not in layout:
            from lod import select

            try:
                allow_hidden = maps if windows and far and maps else False
                keep, stats = select(checked, budget, windows, far, allow_hidden)
                layout["lod_selection"] = stats
                if keep is not None:
                    trial = parse_fbx(base)[0]
                    retain(trial.one("Objects").one("Geometry"), keep)
                    test = read_mesh(encode_fbx(trial))
                    retained = keep.repeat(3)
                    require(
                        np.array_equal(
                            test.position[test.indices], checked.position[checked.indices[retained]]
                        )
                        and np.array_equal(test.normal, checked.normal[retained])
                        and np.array_equal(test.uv, checked.uv[retained]),
                        "Retained attributes changed",
                    )
                    require(
                        test.info["triangles"] == int(keep.sum()) < checked.info["triangles"],
                        "Wrong LOD count",
                    )
                    require(
                        np.allclose(test.info["min_m"], m.info["min_m"], rtol=0, atol=1e-5)
                        and np.allclose(test.info["max_m"], m.info["max_m"], rtol=0, atol=1e-5),
                        "Extents changed",
                    )
                    doc = trial
                    target = keep
                    changes.append("lod_selection")
            except ValueError as e:
                issues.append("lod_review: " + str(e))
    if stem.endswith("_Win") or stem in SAIEH:
        window = read_mesh(encode_fbx(doc))
        key = "removed_window_fragments" if stem.endswith("_Win") else "removed_body_fragments"
        keep, details = narrow_fragments(window, key)
        if stem in SAIEH:
            expected, count = SAIEH[stem]
            require(
                sha(raw) == expected and details.get(key, 0) == count, "Unexpected Saieh fragment profile"
            )
            if not count:
                split_window_tip(doc.one("Objects").one("Geometry"), window)
                new = read_mesh(encode_fbx(doc))
                require(
                    len(new.position) == len(window.position) + 1
                    and np.array_equal(new.position[new.indices], window.position[window.indices])
                    and np.array_equal(new.uv, window.uv)
                    and np.array_equal(new.normal, window.normal),
                    "Window seam attribute drift",
                )
                changes.append("split_window_normal_fan")
        if keep is not None:
            retain(doc.one("Objects").one("Geometry"), keep)
            new = read_mesh(encode_fbx(doc))
            corners = keep.repeat(3)
            require(
                np.array_equal(new.position[new.indices], window.position[window.indices[corners]])
                and np.array_equal(new.normal, window.normal[corners])
                and np.array_equal(new.uv, window.uv[corners]),
                "Retained fragment attributes changed",
            )
            require(
                all(
                    np.allclose(new.info[k], window.info[k], atol=0.00001, rtol=0) for k in ("min_m", "max_m")
                ),
                "Unexpected fragment bounds",
            )
            layout.update(details)
            changes.append(key.replace("removed_", "remove_"))
    out = encode_fbx(doc)
    parse_fbx(out)
    final = read_mesh(out)
    after = measure(final, stem)
    require(
        after["axes"] == before["axes"]
        and after["world_linear"] == before["world_linear"]
        and after["pivot_m"] == before["pivot_m"],
        "Transform drift",
    )
    if target is None and "extrude_m" not in layout:
        require(
            after["triangles"]
            == before["triangles"]
            - layout.get("removed_duplicates", 0)
            - layout.get("removed_window_fragments", 0)
            - layout.get("removed_body_fragments", 0)
            + layout.get("window_support", {}).get("added_faces", 0),
            "Unexpected topology change",
        )
    if budget is not None and after["triangles"] > budget:
        issues.append("lod_budget")
    return out, {
        "input_sha256": sha(raw),
        "output_sha256": sha(out),
        "before": before,
        "after": after,
        "changes": changes,
        "details": layout,
        "review": issues,
    }
