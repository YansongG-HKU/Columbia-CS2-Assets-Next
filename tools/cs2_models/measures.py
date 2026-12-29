"""Cross-check the files used to populate the dashboard and tabular exports."""

from pack import parse, require, sha

LEVELS = {"Main": "近景", "LOD1": "中景", "LOD2": "远景"}
SURFACES = {"Gra": "草地", "Wat": "水面", "Gls": "玻璃"}

WINDOW_COLUMNS = [
    "project",
    "asset",
    "tier",
    "probes",
    "front_support_3m",
    "first_backfaces",
    "front_max_depth_m",
    "intercepts_0.5m",
    "all_frontal_rays_hit_faces",
    "oblique_open_faces",
    "no_witness_faces",
    "no_witness_area_m2",
    "pane_area_m2",
    "unmatched",
    "crossed_cells",
    "min_uv_coverage",
    "max_in_plane_m",
    "max_offset_m",
    "clear_exterior_faces",
    "no_exterior_witness_faces",
    "no_exterior_witness_area_m2",
    "blender_uv_fp32_identical",
    "room_cells",
    "min_v_up",
    "vertical_faces_below_095",
    "fp32_overlap_faces",
    "coplanar_pairs",
    "coplanar_pair_area_m2",
]
SHEET_COLUMNS = [
    "project",
    "asset",
    "tier",
    "shader",
    "uv_area",
    "max_stretch",
    "blender_stretch",
    "blender_uv_fp32_identical",
    "floor_probes",
    "floor_hits",
    "min_clearance_m",
    "max_clearance_m",
    "surface_m2",
    "projected_gap_m2",
    "beyond_01mm_m2",
    "overhead_hits",
    "coplanar_pairs",
    "coplanar_pair_area_m2",
]


def validate_alpha(doc, build):
    require(doc["project"] == build["project"] and doc["revision"] == build["revision"], "Alpha source")
    checked = set()
    for key, info in build["families"].items():
        for tier in ("", "_LOD1", "_LOD2"):
            name = key + tier
            tex = info["textures"][name + "_BaseColor.png"]
            for when, field in (("before", "input_sha256"), ("after", "output_sha256")):
                if not tex[when].get("clipped"):
                    continue
                row = doc["meshes"][name][when]
                require(
                    row["fbx"] == info["meshes"][name][field]
                    and row["png"] == tex[field]
                    and row["transparent_inside"] == row["transparent_centers"] == 0
                    and row["alpha_below_half"] == tex[when]["clipped"],
                    "Alpha coverage " + name,
                )
                checked.add((name, when))
    require(
        checked == {(n, t) for n, checks in doc["meshes"].items() for t in checks},
        "Unexpected alpha evidence",
    )


def measurements(root, build, assessment, readback, window_rows, sheet_rows):
    project = build["project"]
    data = parse((root / "exposure.json").read_bytes())
    require(
        data["revision"] == build["revision"]
        and data["families"].keys() == build["families"].keys()
        and data["build_sha256"] == sha((root / "build.json").read_bytes()),
        "Stale exposure observations",
    )
    validate_alpha(parse((root / "alpha-coverage.json").read_bytes()), build)
    summaries = {}
    for key, info in build["families"].items():
        source = data["families"][key]
        require(
            set(source) == {s for s in info["meshes"] if s.endswith(("_Win", "_Gra", "_Gls", "_Wat"))},
            "Incomplete shader audit " + key,
        )
        for n, observation in source.items():
            contact = observation["contact"]
            require(
                0 <= contact["pair_area_m2"] < 0.0001 and 0 <= contact["opposing"] <= contact["pairs"],
                "Unexpected shader contact " + n,
            )
        result = summaries[key] = dict(panes=[], sheets=[])
        for level, label in LEVELS.items():
            mesh = key + ("_" + level if level != "Main" else "")
            if mesh + "_Win" in source:
                w = source[mesh + "_Win"]
                stats = assessment[key]["windows"][level]
                require(
                    w["probes"] == stats["probes"] == stats["front_within_3m"],
                    "Missing window support " + mesh,
                )
                unseen = len(w["not_observed_faces"])
                require(unseen + w["oblique_open_faces"] == w["frontal_full_faces"], "Window sample count")
                missing = len(w["no_upper_witness_faces"])
                require(
                    missing + len(w["upper_witnesses"]) == w["frontal_full_faces"], "Exterior sample count"
                )
                read = readback[info["directory"] + "/" + mesh + "_Win.fbx"]
                precise = w["precision"]
                require(
                    read["room_uv_identical_fp32"]
                    and read["room_min_uv_area"] > 1.0e-14
                    and precise["overlap"] == 0
                    and precise["min_v_up"] > 0,
                    "Window UV mismatch " + mesh,
                )
                fit = w.get("room_fit", {})
                if level != "Main":
                    require(fit["unmatched"] == 0 and fit["crossed_cells"] == 0, "Unmatched room " + mesh)
                window_rows.append(
                    [
                        project,
                        key,
                        level,
                        w["probes"],
                        stats["front_within_3m"],
                        stats["backfaces"],
                        stats["front_max_depth_m"],
                        w["frontal_intercepts"],
                        w["frontal_full_faces"],
                        w["oblique_open_faces"],
                        unseen,
                        w["not_observed_m2"],
                        w["window_m2"],
                        *[
                            fit.get(k)
                            for k in (
                                "unmatched",
                                "crossed_cells",
                                "min_uv_coverage",
                                "max_in_plane_m",
                                "max_offset_m",
                            )
                        ],
                        len(w["upper_witnesses"]),
                        missing,
                        w["no_upper_witness_area_m2"],
                        read["room_uv_identical_fp32"],
                        precise["room_cells"],
                        precise["min_v_up"],
                        precise["vertical_below_095"],
                        precise["overlap"],
                        w["contact"]["pairs"],
                        w["contact"]["pair_area_m2"],
                    ]
                )
                result["panes"].append(
                    dict(
                        stage=label,
                        blocked=w["frontal_full_faces"],
                        oblique=w["oblique_open_faces"],
                        unseen=unseen,
                        area=w["not_observed_m2"],
                        offset=fit.get("max_offset_m"),
                        noExterior=missing,
                        noExteriorArea=w["no_upper_witness_area_m2"],
                        inPlane=fit.get("max_in_plane_m"),
                        coverage=fit.get("min_uv_coverage"),
                        cells=precise["room_cells"],
                        areaContact=w["contact"]["pair_area_m2"],
                        minV=precise["min_v_up"],
                    )
                )
            for tag, kind in SURFACES.items():
                name = mesh + "_" + tag
                if name not in source:
                    continue
                record = source[name]
                check = readback[info["directory"] + "/" + name + ".fbx"]
                uv = record["uv"]
                require(
                    check["sheet_uv_identical_fp32"]
                    and 1 <= uv["max_stretch"] <= 1.01
                    and check["sheet_max_stretch"] <= 1.01
                    and check["sheet_min_uv_area"] > 0,
                    "Surface UV mismatch " + name,
                )
                bed = record.get("floor", {})
                if tag != "Gls":
                    require(bed["checked"] == bed["support_hits"] > 0, "Missing floor " + name)
                sheet_rows.append(
                    [
                        project,
                        key,
                        level,
                        tag,
                        uv["uv_area"],
                        uv["max_stretch"],
                        check["sheet_max_stretch"],
                        check["sheet_uv_identical_fp32"],
                        *[
                            bed.get(k)
                            for k in (
                                "checked",
                                "support_hits",
                                "min_gap_m",
                                "max_gap_m",
                                "surface_m2",
                                "projected_gap_m2",
                                "beyond_01mm_m2",
                                "overhead_hits",
                            )
                        ],
                        record["contact"]["pairs"],
                        record["contact"]["pair_area_m2"],
                    ]
                )
                result["sheets"].append(
                    dict(
                        stage=label,
                        label=kind,
                        stretch=uv["max_stretch"],
                        floor=bed,
                        areaContact=record["contact"]["pair_area_m2"],
                    )
                )
    return summaries
