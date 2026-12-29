"""Prepare an offline, relocatable Project Root from exact input records. No game writes."""

import argparse
import json
import posixpath
import re
from pathlib import Path, PurePosixPath as P
from collections import Counter

from pack import check_paths, parse, require, sha
from static_fbx import SUB
from geometry import read_mesh, measure
from textures import ROLES, bindings, png_profile, stage_png, write_once, neutral_control
from repair import convert
from palette import consumers, plan
from scope import select_inputs, validate_scope

# Allocate the complete 500-face budget before export. These roofs need
# two and six triangles respectively at the final plane intersections.
# The reduction itself uses the ordinary source, silhouette and support tests.
# Reserve faces before simplification for relief or for coincident surface splits.
FAR_RESERVE = {"BurtonJudsonCourts": 2, "RGGEast": 6, "KellyHall": 40, "GreenHall": 74}

PROP = re.compile(
    r"(?i)(Lamp|Shrub|Bollard|Torchere|EagleGlobe|AlmaMater|GreatGodPan|RodinThinker"
    r"|AlexanderHamilton|BoyleBenjaminFranklin|CharlesLennig|WilliamPepper|PedestrianAcorn"
    r"|ShoemakerPathlight|CarlVonLinne|GeologistMotto)"
)
LEVEL = re.compile(r"_LOD([12])(?=_|$)")


def tier(name):
    match = LEVEL.search(name)
    return int(match[1]) if match else 0


def classify(stem, project):
    if PROP.search(stem):
        return "prop"
    return "bridge" if project == "Skybridge" else "building"


def groups(manifest):
    by_dir = {}
    for name in sorted(manifest):
        p = P(name)
        if p.suffix == ".fbx":
            by_dir.setdefault(str(p.parent), []).append(p.stem)
    seen = set()
    for folder, files in by_dir.items():
        stems = [stem for stem in files if not LEVEL.search(stem) and not SUB.search(stem)]
        require(len(stems) == 1, (folder, stems))
        asset = stems[0]
        require(asset.casefold() not in seen, asset)
        seen.add(asset.casefold())
        for name in files:
            require(LEVEL.sub("", SUB.sub("", name)) == asset, f"Unexpected mesh {name}")
        require(all(asset + level in files for level in ("", "_LOD1", "_LOD2")), asset)
        yield folder, asset, files


def counts(files, key):
    body, total = [0] * 3, [0] * 3
    for name, item in files.items():
        level = tier(name)
        amount = item[key]["triangles"]
        total[level] += amount
        if not SUB.search(name):
            body[level] += amount
    return body, total


CONTROL_OWNER = {
    "NA_HighTrussLamp": "NA_HighTruss_32m",
    "NA_OpenCanopyLamp": "NA_OpenCanopy_16m",
    "NA_HighTruss_32m": "NA_HighTruss_32m",
    "NA_OpenCanopy_16m": "NA_OpenCanopy_16m",
}
SAME_ATLAS = {
    "SkybridgeL12x10_CornerJunction",
    "SkybridgeT24x10_CornerJunction",
    "NA_SplitLevel_24m",
    "Rosenwald_GeologistMotto",
}


def verify_atlas(paths, asset):
    def samples(name):
        return set(map(tuple, read_mesh(paths[name].read_bytes()).uv))

    base = samples(asset)
    return all(samples(asset + suffix) <= base for suffix in ("_LOD1", "_LOD2"))


def family(
    root,
    dest,
    folder,
    asset,
    stems,
    manifest,
    kind,
    allow_partial=False,
    reduce=True,
    changes=None,
    protected=None,
    finishes=None,
    save_bodies=None,
):
    ref = root / "reference"
    config_name = f"{folder}/settings.json"

    def verified(name):
        directory = (changes or {}).get(name, {}).get("folder", "reference")
        require(directory in ("reference", "separated"), "Unknown source path")
        p = root / directory / name
        require(p.resolve().is_relative_to(root.resolve()), name)
        require(p.is_file() and sha(p.read_bytes()) == manifest[name], f"Input missing or stale: {name}")
        return p

    config = parse(verified(config_name).read_bytes())
    one_atlas = asset in SAME_ATLAS and not any(
        n.startswith(folder + "/" + asset + "_LOD2_") and n.endswith(".png") for n in manifest
    )
    control = None
    if asset in CONTROL_OWNER:
        owner = CONTROL_OWNER[asset]
        control = f"{owner}/{owner}_ControlMask.png"
        require(
            control not in manifest
            and not any(k.endswith("_ControlMask.png") for k in config["sharedAssets"]),
            "New authored controls require review",
        )
        for suffix in ("", "_LOD1", "_LOD2"):
            config["sharedAssets"][asset + suffix + "_ControlMask.png"] = posixpath.relpath(control, folder)
        neutral_control(dest / control)
    effective = manifest if not control else {**manifest, control: sha((dest / control).read_bytes())}
    targets = bindings(folder, asset, config, effective, share_far=one_atlas)
    paths = {stem: verified(f"{folder}/{stem}.fbx") for stem in stems}
    for p in set(targets.values()):
        if p != control:
            verified(p)
    rebuild_mid = asset == "NA_AveryHallTrial_6x4"
    if rebuild_mid:
        require(
            read_mesh(paths[asset + "_Win"].read_bytes()).fingerprint()
            == read_mesh(paths[asset + "_LOD1_Win"].read_bytes()).fingerprint(),
            "Avery window versions differ",
        )
        for role in ROLES:
            targets[asset + "_LOD1_" + role + ".png"] = targets[asset + "_" + role + ".png"]
    # Some independently staged packs contain physical but identical mid files.
    # Make the sharing explicit for the importer, only on an exact byte match.
    for role in ROLES:
        mid, main = asset + "_LOD1_" + role + ".png", asset + "_" + role + ".png"
        if effective[targets[mid]] == effective[targets[main]]:
            targets[mid] = targets[main]
    maps = {}
    issues = []
    aliases = {}
    info = {
        "kind": kind,
        "asset": asset,
        "directory": folder,
        "textures": maps,
        "meshes": {},
        "review": issues,
    }
    guard = consumers(root, manifest) if protected is None else protected
    face_plans, map_plans = plan(paths, asset, targets, ref, guard)
    from cutouts import SOURCES, bake_atlas
    from projected import SOURCES as PROJECTED, bake as transfer, LIBRARY, detach_library
    from facades import AUTHORS, bake
    from quadrangle import HASHES, bake as quadrangle
    from hall_geometry import SOURCES as HALLS, WINDOWS

    origins = {}
    baked = {}
    source_maps = None
    if reduce and asset == LIBRARY:
        origins = detach_library(targets, folder, manifest)
    elif reduce and asset in HALLS:
        from hall_atlas import bake as bake_hall

        source_maps = {role: ref / targets[asset + "_LOD2_" + role + ".png"] for role in ROLES}
        baked = bake_hall(asset, paths[asset], targets, ref, dest, guard, manifest)
    elif reduce and asset in PROJECTED:
        atlas = {k: targets[asset + "_LOD2_" + k + ".png"] for k in ROLES}
        source_maps = {role: ref / path for role, path in atlas.items()}
        baked, origins = transfer(asset, paths[asset + "_LOD2"], atlas, targets, ref, dest, guard, manifest)
    elif reduce and asset in HASHES:
        atlas = {k: targets[asset + "_LOD2_" + k + ".png"] for k in ROLES}
        baked, origins = quadrangle(asset, atlas, targets, ref, dest, manifest)
    elif reduce and (asset in SOURCES or asset in AUTHORS):
        atlas = {k: targets[asset + "_LOD2_" + k + ".png"] for k in ROLES}
        make_maps = bake if asset in AUTHORS else bake_atlas
        baked = make_maps(asset, paths[asset + "_LOD2"], atlas, targets, ref, dest, guard)
    from railings import chart_group, protected as clear_rows

    rail_group = chart_group(asset) if reduce else None
    if rail_group:
        for suffix in ("", "_LOD1", "_LOD2") if rail_group == "junction" else ("", "_LOD2"):
            require(
                clear_rows(read_mesh(paths[asset + suffix].read_bytes()).uv, rail_group),
                "Existing UVs overlap the proposed railing strip",
            )
    staged = {}
    for name, rel in sorted(targets.items()):
        if rel in staged:
            if rel != folder + "/" + name:
                aliases[name] = posixpath.relpath(rel, folder)
            maps[name] = staged[rel]
            continue
        source_rel = origins.get(rel, rel)
        original = ref / source_rel
        path = dest / rel
        far_texture = "_LOD2_" in name and rel not in {v for k, v in targets.items() if "_LOD2_" not in k}
        if rail_group and (rail_group == "junction" or far_texture):
            before = png_profile(original)
            after, changes = stage_png(
                original, path, before, far_texture, map_plans.get(rel), rel, rail_group
            )
        elif rel == control:
            before, after, changes = None, png_profile(path), ["neutral_control_rgba_zero"]
        elif rel in baked:
            before = png_profile(original)
            after, changes = baked[rel]
        elif not path.exists():
            before = png_profile(original)
            after, changes = stage_png(original, path, before, far_texture, map_plans.get(rel), rel)
        else:
            # A previous family may have written this shared physical texture.
            before = png_profile(original)
            after, changes = (
                stage_png(original, path, before, far_texture, map_plans.get(rel), rel)
                if rel in map_plans or before["flags"] or (far_texture and before["side"] > 1024)
                else (before, [])
            )
            if not changes:
                require(sha(path.read_bytes()) == manifest[source_rel], f"Stale map {rel}")
        if rel != folder + "/" + name:
            aliases[name] = posixpath.relpath(rel, folder)
        maps[name] = {
            "path": rel,
            "input_sha256": manifest.get(source_rel),
            "output_sha256": sha(path.read_bytes()),
            "before": before,
            "after": after,
            "changes": changes,
        }
        if source_rel != rel:
            maps[name]["input_path"] = source_rel
        staged[rel] = maps[name]
        for flag in after["flags"]:
            if flag == "negative_z":
                info.setdefault("normal_review", {})[rel] = after["negative_z"]
            else:
                issues.append(name + ":" + flag)
    if face_plans:
        info["palettes"] = {name: plan_value.report() for name, plan_value in face_plans.items()}
    for level in ("", "_LOD1", "_LOD2"):
        resolutions = {maps[asset + level + "_" + role + ".png"]["after"]["side"] for role in ROLES}
        if len(resolutions) != 1:
            issues.append("resolution_mismatch" + level)
        if level == "_LOD2" and max(resolutions) > 1024 and not one_atlas:
            issues.append("far_atlas_size")
    for role in ROLES:
        if (
            maps[asset + "_LOD1_" + role + ".png"]["output_sha256"]
            != maps[asset + "_" + role + ".png"]["output_sha256"]
        ):
            issues.append("distinct_mid_atlas:" + role)
    if one_atlas:
        info["explicit_far_sharing"] = True
        info["uv_subset"] = verify_atlas(paths, asset)
        if rail_group:
            info["source_uv_subset"] = info.pop("uv_subset")
            info["uv_subset"] = False
            info["additional_chart"] = "guarded_junction_rails"
        if not info.get("source_uv_subset", info["uv_subset"]):
            issues.append("verify_shared_atlas")
    config["sharedAssets"] = dict(sorted(aliases.items()))
    dst_config = (json.dumps(config, indent=2, ensure_ascii=False) + "\n").encode()
    write_once(dest / config_name, dst_config)
    info["settings_sha256"] = sha(dst_config)
    files = info["meshes"]
    streams = {}
    uncut_main = final_main = None
    for stem in sorted(stems, key=lambda s: (tier(s), s)):
        level = tier(stem)
        prefix = asset + ("_LOD" + str(level) if level else "")
        budget = None
        if reduce and kind == "building" and not SUB.search(stem) and level:
            budget = (
                (files[asset]["after"]["triangles"] - 1) // 2
                if level == 1
                else 500 - FAR_RESERVE.get(asset, 0)
            )
        pngs = {role: dest / targets[prefix + "_" + role + ".png"] for role in ROLES}
        use_rooms = prefix == "NA_WistarInstituteSiteFitTrial_16x10_LOD2" or (
            reduce and level == 2 and asset in HALLS
        )
        win = asset + "_Win" if use_rooms else prefix + "_Win"
        windows = (
            [read_mesh(paths[win].read_bytes())]
            if kind == "building" and not SUB.search(stem) and win in paths
            else []
        )
        use_main = rebuild_mid and stem == asset + "_LOD1"
        reuse_rooms = use_rooms and stem.endswith("_Win")
        content = paths[asset + "_Win"] if reuse_rooms else paths[asset] if use_main else paths[stem]
        binary, rec = convert(
            content.read_bytes(),
            stem,
            pngs,
            budget,
            windows,
            level == 2,
            face_plans.get(stem),
            source_maps=source_maps if level == 2 else None,
            main_path=paths[asset] if level == 2 else None,
        )
        if reduce and stem.endswith("_Win"):
            from pane_partition import PROFILES, revise

            if stem == asset + "_Win":
                uncut_main = binary
            if stem in PROFILES:
                binary, rec = revise(binary, stem, rec, uncut_main if level else None, final_main)
            if stem == asset + "_Win":
                final_main = binary
        if reduce and stem.endswith("_Gls"):
            from glass_join import GLAZING, join

            if stem in GLAZING:
                binary, rec = join(binary, stem, rec)
        if reduce and stem.endswith("_LOD2_Win"):
            from pane_alignment import CLAUDIA, cohen_reveal

            if stem == CLAUDIA:
                binary, rec = cohen_reveal(stem, binary, rec, streams)
        if use_main:
            previous = paths[stem].read_bytes()
            prior = measure(read_mesh(previous), stem)
            require(
                prior["min_m"] == rec["after"]["min_m"] and prior["max_m"] == rec["after"]["max_m"],
                "Avery Hall bounds changed",
            )
            rec["details"]["rebuilt_from_main"] = {
                "stem": asset,
                "input_sha256": rec["input_sha256"],
                "main_triangles": rec["before"]["triangles"],
            }
            rec.update(before=prior, input_sha256=sha(previous))
            rec["changes"].append("derive_mid_from_main_atlas")
        if reuse_rooms:
            # Wistar has 558 near-zero-width fragments. The two hall bodies
            # now match the master wall planes. Reuse their intact native rooms
            # only after checking alignment and backing on the actual far body.
            from assessment import room_mapping, room_registration
            from support import points, trace

            prior = paths[stem].read_bytes()
            old_id, new_id, limit = (
                WINDOWS[asset]
                if asset in HALLS
                else (
                    "e4529ffef9f969fed28ac09b7b20b96c96dba2317a65509e63a99f296cc3f804",
                    "96209c5fb66950dcf1e99e90043874804726927b1a35210f4b7a149bdc3b17ed",
                    0.014,
                )
            )
            require(sha(prior) == old_id and rec["input_sha256"] == new_id, "Unreviewed native rooms")
            old = read_mesh(prior)
            new = read_mesh(binary)
            require(
                new.fingerprint() == read_mesh(streams[asset + "_Win"]).fingerprint(),
                "Different main window attributes",
            )
            match = room_mapping(new, old)
            registration = room_registration(new, old)
            require(
                match["retained_fraction"] > 0.9999
                and match["outside_fraction"] < 0.0001
                and not registration["crossed_cells"]
                and registration["max_distance_m"] < limit
                and (
                    asset not in HALLS
                    or (not registration["unmatched"] and registration["max_in_plane_m"] < 0.00001)
                ),
                "Different native rooms",
            )
            body_mesh = read_mesh(streams[prefix])
            if asset in HALLS:
                from hall_atlas import displayed, PREFIX
                from PIL import Image

                with Image.open(pngs["BaseColor"]) as image:
                    body_mesh = displayed(body_mesh, PREFIX + asset, image)
            hit = trace(body_mesh, *points(new, True))
            require(
                hit.hit.all()
                and hit.facing.all()
                and hit.distance.max() < (0.0801 if asset in HALLS else 0.006),
                "Native room backing",
            )
            rec["details"]["window_source"] = dict(
                stem=asset + "_Win",
                input_sha256=rec["input_sha256"],
                coverage=match,
                registration=registration,
                backing=hit.summary(),
            )
            rec.update(before=measure(old, stem), input_sha256=sha(prior))
            rec["changes"].append("reuse_main_windows")
        if (
            reduce
            and level
            and not SUB.search(stem)
            and (kind == "bridge" or asset.startswith("NA_GardenShrubBed_"))
        ):
            from bridge_lod import rebuild

            binary, rec = rebuild(asset, stem, streams[asset], files[asset], binary, rec, pngs)
        streams[stem] = binary
        files[stem] = rec
        for flag in rec["after"]["flags"] + rec["review"]:
            issues.append(stem + ":" + flag)
    # Align transforms after all source-locked geometry operations.
    if reduce:
        from mid_details import restore
        from object_basis import family as align_family

        restore(streams, info)
        align_family(streams, files, asset)
        if asset == "WoodlawnDining":
            from dining_lod import revise
        else:
            from far_details import revise

        revise(streams, info)
        from tangent_frames import apply as restore_frames

        restore_frames(streams, files, asset)
        from corner_normals import apply as orient_corners

        orient_corners(streams, files, asset)
        from oculus import ASSET as CHAPEL, apply as open_gable, verify as verify_gable

        if asset == CHAPEL:
            open_gable(streams, info)
        if save_bodies is not None:
            for level in ("", "_LOD1", "_LOD2"):
                stem = asset + level
                write_once(save_bodies / folder / (stem + ".fbx"), streams[stem])
        if finishes:
            from surface_edits import apply

            apply(streams, files, asset, finishes)
            from window_cull import apply as trim_hidden

            trim_hidden(streams, info, asset)
            if asset == CHAPEL:
                verify_gable(streams, info)
    for stem, binary in streams.items():
        write_once(dest / folder / (stem + ".fbx"), binary)
    info["original_body"], info["original_total"] = counts(files, "before")
    body, total = counts(files, "after")
    info.update(body=body, total=total)
    if kind == "building":
        if body[1] * 2 >= body[0]:
            issues.append("building_lod1")
        if body[2] > 500:
            issues.append("building_lod2")
    for tag in ("Win", "Gls", "Gra", "Wat"):
        if (asset + "_" + tag in files) != (asset + "_LOD1_" + tag in files):
            issues.append("mid_match:" + tag)
    axes = {tuple(r["after"]["axes"]) for r in files.values()}
    if len(axes) != 1:
        issues.append("mixed_axes")
    if files[asset]["after"]["axes"][1] != 2:
        issues.append("up_axis_review")
    return info


def build(root, dest, project, partial=False, only=None, reduce=True, withhold=False, save_bodies=None):
    record = parse((root / "inputs.json").read_bytes())
    require(not (withhold and (partial or only or not reduce)), "Invalid partial selection")
    expected, withheld = (
        (record["expected"], {}) if partial else select_inputs(root, record, project, withhold)
    )
    require(expected, "Missing pinned candidate manifest")
    require(
        project == root.name or record["origin"] != "pinned_bridge_meshes_plus_hash_verified_maps",
        "Bridge project mismatch",
    )
    check_paths(expected)
    require(not dest.resolve().is_relative_to(root.resolve()), "Output must be outside evidence")
    if save_bodies is not None:
        require(reduce and not (partial or only), "Save intermediate bodies only for a complete build")
        for other in (dest.resolve(), root.resolve()):
            require(
                not save_bodies.resolve().is_relative_to(other)
                and not other.is_relative_to(save_bodies.resolve()),
                "Intermediate bodies need a separate directory",
            )
    dest.mkdir(exist_ok=True, parents=True)
    index = {
        "project": project,
        "basis": record["origin"],
        "revision": record["commit"],
        "families": {},
        "pending": {},
        "scope_complete": False,
        "withheld": withheld,
        "source_complete": record["complete"],
        "editor": "untested",
        "release": "not approved",
    }
    finishes = {}
    if reduce:
        from surface_edits import manifest, digest

        finishes = manifest(project, record["commit"])
        index["body_plan"] = digest(finishes)
    protected = consumers(root, expected)
    for folder, asset, files in groups(expected):
        if only and not re.search(only, asset):
            continue
        try:
            info = family(
                root,
                dest,
                folder,
                asset,
                files,
                expected,
                classify(asset, project),
                partial,
                reduce,
                record["changes"],
                protected,
                finishes,
                save_bodies,
            )
            index["families"][asset] = info
            print(asset, info["body"], len(info["review"]), "flags", flush=True)
        except (ValueError, KeyError, FileNotFoundError) as exc:
            index["pending"][asset] = str(exc)
            print("PENDING", asset, str(exc), flush=True)
            if not partial:
                raise
        (root / "build.json").write_text(
            json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    require(index["families"] or partial, "No models")
    if not (partial or only or not reduce):
        index["scope_complete"] = True
        validate_scope(root, index)
    (root / "build.json").write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return index


def verify(root, dest):
    """Re-open actual files and resolve every logical texture relative to its consumer."""
    data = parse((root / "build.json").read_bytes())
    if data.get("scope_complete"):
        validate_scope(root, data)
        if data.get("body_plan"):
            from surface_edits import validate
            from tangent_frames import validate as validate_frames

            validate(data)
            validate_frames(data)
            from corner_normals import validate as validate_corners

            validate_corners(data)
            from window_cull import report as verify_windows

            verify_windows(data)
    inventory = {}
    rels = [p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()]
    check_paths(rels)
    for rel in rels:
        path = dest / rel
        require(path.resolve().is_relative_to(dest.resolve()), rel)
        inventory[rel] = sha(path.read_bytes())
    required = set()
    for stem, info in data["families"].items():
        folder = info["directory"]
        name = folder + "/settings.json"
        required.add(name)
        require(inventory[name] == info["settings_sha256"], name)
        config = parse((dest / name).read_bytes())
        actual = bindings(folder, stem, config, inventory)
        require(len(actual) == len(info["textures"]) == 15, stem)
        for alias, path in actual.items():
            required.add(path)
            row = info["textures"][alias]
            require(row["path"] == path and inventory[path] == row["output_sha256"], alias)
        for n, rec in info["meshes"].items():
            path = f"{folder}/{n}.fbx"
            required.add(path)
            require(inventory[path] == rec["output_sha256"], path)
            blob = (dest / path).read_bytes()
            mesh = read_mesh(blob)
            if data.get("scope_complete") and n.endswith(("_Gls", "_Gra", "_Wat")):
                from sheet_uv import verify_import_precision

                verify_import_precision(blob, mesh, n)
            if data.get("scope_complete") and data.get("body_plan"):
                from import_precision import inspect

                inspect(blob, rec["after"], rec["details"].get("tangent_frames", {}).get("corners", 0))
            measured = measure(mesh, n)
            require(measured == rec["after"], f"FBX readback drift {n}")
            if data.get("scope_complete"):
                from object_basis import equal, check_basis

                check_basis(measured)
                require(equal(measured, info["meshes"][stem]["after"]), "FBX family basis mismatch " + n)
    require(required == set(inventory), f"Unexpected members: {sorted(set(inventory) - required)[:5]}")
    (root / "output_sha256.json").write_text(
        json.dumps(inventory, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    print("Verified", len(inventory), "files", Counter(P(n).suffix for n in inventory))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("project", choices=["Columbia", "Next", "Penn", "Skybridge", "Chicago"])
    cli.add_argument("evidence", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--partial", action="store_true")
    cli.add_argument("--only")
    cli.add_argument(
        "--withhold-rosenwald-prop",
        action="store_true",
        help="Build 89 campus families and record the exact unlocated sculpture",
    )
    cli.add_argument(
        "--save-bodies",
        type=Path,
        help="Save registered bodies before surface edits for a separate comparison",
    )
    cli.add_argument("--audit-only", action="store_true")
    cli.add_argument("--no-reduction", action="store_true")
    args = cli.parse_args()
    require(not (args.audit_only and args.save_bodies), "Cannot write inputs in audit mode")
    if not args.audit_only:
        build(
            args.evidence,
            args.output,
            args.project,
            args.partial,
            args.only,
            not args.no_reduction,
            args.withhold_rosenwald_prop,
            args.save_bodies,
        )
    verify(args.evidence, args.output)
