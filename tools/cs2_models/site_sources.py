"""Resolve placement evidence in the exact model archives used for each build."""

from pack import parse, require, sha, Tree, ziprows

CHAPEL = "NA_StPaulsChapelTrial_4x6"
HAMILTON = "NA_HamiltonHall_8x4"
EARL = "NA_EarlHall_3x5"
BUTLER = "NA_ButlerLibrary_11x7"
TORCH = "NA_StPaulsBianchiniTorchere"
STATUE = "NA_HamiltonHall_AlexanderHamilton"

DOCUMENTS = {
    "chapel_next": (
        "Next",
        "model-stage/20261224/StPaulsChapelTrial/StPauls-Next-trial-source-separated-ground-lamps-delta.zip!"
        "actual-ground-and-lamp-placement-plan.json",
    ),
    "chapel": (
        "Columbia",
        "model-stage/20261224/Old-StPaulsChapel/Old-StPaulsChapel-ground-lamp-separation-source-preservation-delta.zip!"
        "actual-ground-and-lamp-placement-plan.json",
    ),
    "earl": (
        "Columbia",
        "model-stage/20261224/columbia-followup/Hamilton-Earl-surface-separation/Hamilton-Earl-exact-surface-separation-model-delta-20261224.zip!"
        "EarlHall/ground-surface-footprint-placement.json",
    ),
    "hamilton": (
        "Columbia",
        "model-stage/20261224/columbia-followup/Hamilton-Earl-surface-separation/Hamilton-Earl-exact-surface-separation-model-delta-20261224.zip!"
        "HamiltonHall/ground-surface-footprint-placement.json",
    ),
    "butler": (
        "Columbia",
        "model-stage/20261224/columbia-followup/Butler-raised-planter-surface/Butler-raised-native-Grass-and-ground-Surface-reference-model-delta-20261224.zip!"
        "central-Butler-Lawn-OSM-source-terrain-placement.json",
    ),
    "torcheres": (
        "Columbia",
        "model-stage/20261224/StPaulsChapel-Bianchini-torcheres/StPaulsChapel-Bianchini-real-reference-left-right-torcheres-model-only-20261224.zip!"
        "actual-physical-assembly-UV-placement-proof.json",
    ),
    "statue": (
        "Columbia",
        "model-stage/20261224/AlexanderHamilton/AlexanderHamilton-source-exact-portable-model-only-20261224.zip!"
        "Hamilton-placement-model-support.json",
    ),
    "eagle": (
        "Columbia",
        "model-qa/20261224-0500/campus-lamps-model-only/columbia-globe-original-model-proof.json",
    ),
    "penn": ("Penn", "model-qa/20261224-0500/campus-lamps-model-only/penn-lamp-offline-model-proof.json"),
}


def documents(home, repos):
    data = {}
    evidence = {}
    for p, repo in repos.items():
        recovered = parse((home / p / "recovery.json").read_bytes())
        root = recovered["commit"]
        with Tree(repo, root) as tree:
            for name, (project, entry) in DOCUMENTS.items():
                if p != project:
                    continue
                rel, sep, member = entry.partition("!")
                blob = tree.read(rel)
                record = dict(project=p, commit=root, path=entry, sha256=sha(blob))
                if sep:
                    require(sha(blob) == recovered["archives"][rel], rel)
                    inputs = dict(ziprows(blob))
                    blob = inputs[member]
                    record.update(document_sha256=sha(blob))
                    if name in ("torcheres", "statue"):
                        names = [TORCH + "Left", TORCH + "Right"] if name == "torcheres" else [STATUE]
                        for key in names:
                            for suffix in ("", "_LOD1", "_LOD2"):
                                fbx = key + suffix + ".fbx"
                                exact = [sha(b) for k, b in inputs.items() if k.split("/")[-1] == fbx]
                                require(
                                    exact
                                    == [
                                        d for k, d in recovered["expected"].items() if k.split("/")[-1] == fbx
                                    ]
                                    and len(exact) == 1,
                                    "Missing placement model " + fbx,
                                )
                evidence[name] = record
                data[name] = parse(blob)
    require(
        data.keys() == DOCUMENTS.keys() and data["chapel"] == data["chapel_next"], "Incomplete site plans"
    )
    manifest = parse((home / "Next" / "placement" / "manifest.json").read_bytes())
    require(
        evidence["torcheres"]["sha256"] == manifest["shared_prop_sha256"], "Different chapel lamp archive"
    )
    require(
        sha((home / "Next" / "placement" / "actual-ground-and-lamp-placement-plan.json").read_bytes())
        == evidence["chapel_next"]["document_sha256"],
        "Chapel placement drift",
    )
    return data, evidence


def y_up(point):
    """Convert the Blender source frame once. Return FBX X, Y up, Z."""
    x, y, z = point
    return [x, z, -y]


def ground(data):
    result = {}

    def record(name, lot, beds, area, curb):
        return dict(
            asset=name,
            lot=lot,
            beds=[x["polygon_xy_relative_to_building_pivot_m"] for x in beds],
            area=area,
            curb=curb,
            raised=False,
        )

    plan = data["chapel"]
    result[CHAPEL] = record(
        CHAPEL,
        plan["source_paving_lot_rectangle_m"],
        plan["grass_polygons"],
        plan["grass_total_m2"],
        plan["source_curb_height_m"],
    )
    for name, k in [(EARL, "earl"), (HAMILTON, "hamilton")]:
        plan = data[k]
        m = plan["ground_model_delta"]
        result[name] = record(
            name,
            m["source_generic_lot_rect_m"],
            plan["polygons"],
            plan["aggregate_source_area_m2"],
            m["near_mid_curb_height_m"],
        )
    page = data["butler"]
    plan = page["procedural_asset_separate_raised_planters"]
    x, y, u, v = page["asset_local_nominal_lot_metres"]
    lawn = page["separate_central_lawn_terrain_Surface_placement_only"]
    result[BUTLER] = dict(
        asset=BUTLER,
        lot=[[x, y], [u, y], [u, v], [x, v]],
        beds=plan["source_top_footprints_xy_m"],
        area=plan["source_total_raised_grass_area_m2"],
        height=plan["top_z_m"],
        curb=plan["outer_concrete_structure_top_z_m"],
        raised=True,
        external=dict(
            polygon=lawn["central_lawn_asset_relative_closed_polygon_xy_m"],
            source=lawn["OSM_way"],
            area=lawn["mapped_area_m2"],
            attribution=lawn["attribution"],
            license="https://www.openstreetmap.org/copyright",
        ),
    )
    return result


def props(data):
    chapel = data["chapel"]
    result = {}
    for i, side in enumerate(("Left", "Right")):
        position = chapel["source_lamp_locations_m"][i]
        proof = data["torcheres"][side]
        require(
            len(proof) == 3 and all(v["position_m"] == position for v in proof.values()), "Lamp pose changed"
        )
        result[TORCH + side] = dict(
            parent=CHAPEL, source=position, offset=y_up(position), source_key="torcheres"
        )
    h = data["statue"]
    require(
        h["candidate_placement_is_not_survey"]
        and h["source_model_body_after_ground_separation"] == HAMILTON + ".fbx",
        "Statue reference",
    )
    position = h["candidate_XY_relative_to_approximate_OSM_bbox_center_m"] + [0.0]
    result[STATUE] = dict(parent=HAMILTON, source=position, offset=y_up(position), source_key="statue")
    return result


def effects(data):
    import math

    out = {}
    for group in ("penn", "eagle"):
        for name, info in data[group].items():
            p = info["editor_light_anchor_m"]
            require(info["editor_light_effect_required"], "No light effect expected")
            out[name] = [dict(source=p, local=y_up(p), cct=info["effect_CCT_K"], source_key=group)]
    # REFERENCE-SCOPE-AND-PLACEMENT.md inside the pinned torchere source.
    # The height of 5.4 m in the separation plan describes the removed lamp.
    for side in ("Left", "Right"):
        points = [[0.0, 0.0, 3.18]]
        for degrees in (45, 135, 225, 315):
            a = math.radians(degrees)
            points.append([0.29 * math.cos(a), 0.29 * math.sin(a), 3.075])
        out[TORCH + side] = [dict(source=p, local=y_up(p), cct=None, source_key="torcheres") for p in points]
    return out
