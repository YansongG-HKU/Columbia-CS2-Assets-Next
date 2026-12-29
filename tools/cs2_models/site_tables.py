"""Cross-check measured placement before writing the site and lighting schedules.

Plans in the source archives are Blender XY. Tables and on-screen plots use
the exported FBX coordinate convention X right, Y up, Z towards the viewer.
The overhead silhouette is illustrative. Bounds use the actual mesh vertices.
"""

import cv2
import numpy as np

from assessment import placement
from geometry import read_mesh
from lod import raster
import lot_edges
from pack import parse, sha, require, check_name
from site_sources import DOCUMENTS, STATUE, y_up

LEVELS = ("Main", "LOD1", "LOD2")
SITE_GROUP = {"Next", "Columbia", "Penn"}


def projection(root, info, checked):
    asset = info["asset"]
    parts = {}
    records = []
    for key, r in info["meshes"].items():
        if "_LOD" in key:
            continue
        path = root / check_name(info["directory"]) / (check_name(key) + ".fbx")
        raw = path.read_bytes()
        require(sha(raw) == r["output_sha256"], "Outline input changed")
        parts[key] = read_mesh(raw)
        records.append(r["after"])
    require(placement(asset, parts[asset], records) == checked, "Placement record drift " + asset)
    lo = np.min([m.position.min(0) for m in parts.values()], axis=0)
    hi = np.max([m.position.max(0) for m in parts.values()], axis=0)
    mid = ((hi + lo) / 2)[[0, 2]]
    res = 768
    pitch = max((hi - lo)[[0, 2]]) / (res - 8)
    center = (res - 1) / 2.0
    require(pitch > 0, "Building width")
    mask = np.zeros((res, res), np.uint8)
    for m in parts.values():
        screen = m.position[:, [0, 2, 1]].copy()
        screen[:, :2] = (screen[:, :2] - mid) / pitch + center
        tri = m.indices[m.triangles()].copy()
        # Reverse projected Z for the rasterizer's face test. The pixel
        # rows still run in the +Z direction when displayed from above.
        owner, _ = raster(screen, tri[:, ::-1], np.ones(len(tri), bool), res)
        mask |= (owner >= 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    rings = []
    for loop in contours:
        if cv2.contourArea(loop) < 3:
            continue
        line = cv2.approxPolyDP(loop, 0.67, True).reshape(-1, 2)
        if len(line) >= 3:
            rings.append(((line - center) * pitch + mid).round(4).tolist())
    require(rings, "No visible roof " + asset)
    combined = lot_edges.envelope(info)
    edges = lot_edges.survey(root, info, checked, parts)
    require(
        combined["centered"] == checked["min_centered_cells"]
        and combined["shifted"] == checked["min_shifted_cells"],
        "Distant geometry needs more cells than Main. Reassess placement " + asset,
    )
    return dict(
        placement=checked,
        outline=rings,
        pixel_m=float(pitch),
        edges=edges,
        allTiers=combined,
        xz_m=[lo[[0, 2]].tolist(), hi[[0, 2]].tolist()],
    )


def site_models(home, projects):
    if not SITE_GROUP.issubset(projects):
        return {}
    data = parse((home / "site-plans.json").read_bytes())
    require(
        data["builds"] == {p: sha((home / p / "build.json").read_bytes()) for p in SITE_GROUP}
        and data["editor"] == "untested",
        "Placement inputs changed",
    )
    refs = data["references"]
    require(set(refs) == set(DOCUMENTS), "Placement reference set")
    for key, (project, path) in DOCUMENTS.items():
        src = refs[key]
        require(
            src["path"] == path
            and src["commit"] == parse((home / project / "inputs.json").read_bytes())["commit"]
            and len(src["document_sha256"] if "!" in path else src["sha256"]) == 64,
            "Placement document " + key,
        )
    return data["models"]


def export(home, models, sites, write):
    registry = {m["id"]: m for m in models}
    require(sites.keys() <= registry.keys(), "Placement asset missing")
    lots = [
        [
            "project",
            "asset",
            "width_m",
            "height_m",
            "depth_m",
            "min_y_m",
            "max_y_m",
            "center_x_m",
            "center_z_m",
            "centered_cells_x",
            "centered_cells_z",
            "translated_cells_x",
            "translated_cells_z",
            "named_cells_x",
            "named_cells_z",
            "overhang_x_m",
            "overhang_z_m",
            "ground_contact",
            "intersecting_triangles",
            "ground_faces",
            "downward_ground_faces",
            "editor",
            "all_tiers_x_min",
            "all_tiers_z_min",
            "all_tiers_x_max",
            "all_tiers_z_max",
            "all_tiers_center_x",
            "all_tiers_center_z",
            "all_tiers_centered_cells_x",
            "all_tiers_centered_cells_z",
            "all_tiers_shifted_cells_x",
            "all_tiers_shifted_cells_z",
        ]
    ]
    beds = [
        [
            "project",
            "asset",
            "layer",
            "ring",
            "vertex",
            "x_m",
            "y_m",
            "z_m",
            "blender_x_m",
            "blender_y_m",
            "all_rings_area_m2",
            "curb_top_m",
            "data_source",
            "attribution",
            "license",
            "editor",
        ]
    ]
    props = [
        [
            "project",
            "parent",
            "prop_project",
            "prop",
            "placement_reference",
            "x_m",
            "y_m",
            "z_m",
            "blender_x_m",
            "blender_y_m",
            "blender_z_m",
            "min_clearance_m",
            "level_probes",
            "base_probes",
            "editor",
        ]
    ]
    lights = [
        [
            "project",
            "asset",
            "anchor",
            "x_m",
            "y_m",
            "z_m",
            "blender_x_m",
            "blender_y_m",
            "blender_z_m",
            "cct_K",
            "main_delta_m",
            "lod1_delta_m",
            "lod2_delta_m",
            "editor_effect",
        ]
    ]
    for model in models:
        p, k = model["p"], model["asset"]
        if model["kind"] == "building":
            pl = model["plot"]["placement"]
            entire = model["plot"]["allTiers"]
            lots.append(
                [
                    p,
                    k,
                    *pl["envelope_m"],
                    *pl["grade_bounds_m"],
                    *pl["center_xz_m"],
                    *pl["min_centered_cells"],
                    *pl["min_shifted_cells"],
                    *pl.get("named_cells", ["", ""]),
                    *pl.get("overhang_m", ["", ""]),
                    int(pl["terrain_contact"]),
                    pl["plane_crossings"],
                    pl["terrain_plane_faces"],
                    pl["downward_ground_faces"],
                    "untested",
                    *entire["xz"][0],
                    *entire["xz"][1],
                    *entire["center"],
                    *entire["centered"],
                    *entire["shifted"],
                ]
            )
        if model["id"] not in sites:
            continue
        site = sites[model["id"]]
        model["site"] = site
        model["tags"].append("site")
        if "plan" in site:
            plan = site["plan"]
            require(
                plan["asset"] == k and set(site["ground"]["levels"]) == set(LEVELS), "Placement level set"
            )

            def add(rings, layer, area, height, curb="", data=None, p=p, k=k):
                details = data or {}
                for r, ring in enumerate(rings, 1):
                    for i, (x, y) in enumerate(ring, 1):
                        beds.append(
                            [
                                p,
                                k,
                                layer,
                                r,
                                i,
                                x,
                                height,
                                -y,
                                x,
                                y,
                                area,
                                curb,
                                details.get("source", "archive"),
                                details.get("attribution", ""),
                                details.get("license", ""),
                                "untested",
                            ]
                        )

            add([plan["lot"]], "source_lot", site["ground"]["lot_m2"], 0)
            add(
                plan["beds"],
                "native_Gra" if plan["raised"] else "terrain_Surface",
                plan["area"],
                plan.get("height", 0),
                plan["curb"],
            )
            if "external" in plan:
                d = plan["external"]
                add([d["polygon"]], "external_terrain_Surface", d["area"], 0, data=d)
            for prop, v in site["props"].items():
                owner = "Columbia/" + prop
                require(
                    owner in registry
                    and v["parent"] == k
                    and v["offset"] == y_up(v["source"])
                    and set(v["checks"]) == set(LEVELS),
                    "Site prop " + prop,
                )
                q = list(v["checks"].values())
                require(
                    all(
                        z["clear_of_building"]
                        and z["min_projected_clearance_m"] > 0.001
                        and z["base_on_grade"] == z["base_probes"] == 49
                        for z in q
                    ),
                    "Prop interference " + prop,
                )
                props.append(
                    [
                        p,
                        k,
                        "Columbia",
                        prop,
                        "candidate_not_survey" if prop == STATUE else "source",
                        *v["offset"],
                        *v["source"],
                        min(z["min_projected_clearance_m"] for z in q),
                        sum(z["base_on_grade"] for z in q),
                        sum(z["base_probes"] for z in q),
                        "untested",
                    ]
                )
        if "lights" in site:
            for i, v in enumerate(site["lights"]):
                error = [site["emission"][j]["anchors"][i]["center_error_m"] for j in LEVELS]
                require(v["local"] == y_up(v["source"]) and max(error) <= 0.03, "Anchor registration")
                lights.append(
                    [p, k, i + 1, *v["local"], *v["source"], v["cct"] or "", *error, "required_untested"]
                )
    require(len(lots) - 1 == sum(m["kind"] == "building" for m in models), "Incomplete lot table")
    require(all(len(v) == len(lots[0]) for v in lots), "Column shape lots")
    write(home / "lots.csv", lots)
    write(home / "lot-edges.csv", list(lot_edges.export(models)))
    if sites:
        require(len(lights) == 14 and len(props) == 6 and len(sites) == 10, "Incomplete placement records")
        for name, rows in (("site-surfaces", beds), ("site-props", props), ("light-anchors", lights)):
            require(all(len(v) == len(rows[0]) for v in rows), "Column shape " + name)
            write(home / (name + ".csv"), rows)
