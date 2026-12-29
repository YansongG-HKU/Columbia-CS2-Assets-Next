"""Independently measure input and output surfaces from their actual mesh bytes."""

import argparse
import json
from pathlib import Path

from depth_check import correspondence, oriented
from geometry import read_mesh
from pack import parse, sha, require, check_name
from scope import validate_scope
from surface_edits import validate, manifest, replace, LEVELS
from surface_plan import sample, image_of
from surface_review import inspect
from textures import write_once


HEAD = [
    "project",
    "body",
    "triangles_before_surface_repair",
    "triangles_ready",
    "repair",
    "coplanar_pairs_before",
    "conflict_pixels_before",
    "conflict_pixels_after",
    "peak_conflict_fraction_before",
    "peak_conflict_fraction_after",
    "extra_camera_count",
    "extra_camera_conflict_pixels",
    "extra_camera_peak_fraction",
    "minimum_silhouette_iou",
    "changed_pixels_over_1mm",
    "window_probes",
    "reserve_count",
    "source_body_sha256",
    "output_body_sha256",
]


def sum_frames(rows):
    return sum(v["conflict_pixels"] for v in rows), max((v["peak_fraction"] for v in rows), default=0.0)


def check_support(stem, info, support):
    win = info["meshes"].get(stem + "_Win")
    if not win:
        require(support == {}, stem + " unexpected backing data")
        return None
    from support import DENSE

    n = win["after"]["triangles"] * len(DENSE)
    from backing_evidence import validate as compare_support

    require(n > 0 and set(support) == {"before", "after"}, stem + " incomplete window support")
    compare_support(support, n)
    return n


def finish_rows(build, book):
    project = build["project"]
    require(
        project == book["project"]
        and build["revision"] == book["revision"]
        and book["plan"] == build["body_plan"],
        "Stale surface evidence",
    )
    improved = set()
    if "perspectives" in book:
        from perspective_audit import perspective_rows

        extended = perspective_rows(build, book["perspectives"])[1:]
        improved = {r[1] for r in extended if r[5] + r[9] > 0}
    rows = [HEAD]
    for key, v in build["families"].items():
        for i, level in enumerate(("", "_LOD1", "_LOD2")):
            n = key + level
            test = book["bodies"][n]
            model = v["meshes"][n]
            p = model["details"].get("surface_finish")
            is_edit = p is not None
            require(
                test["verified"] == model["output_sha256"]
                and test["final"] == v["body"][i]
                and (test["base"] != test["verified"]) == is_edit,
                n + " output binding",
            )
            pre, peak = sum_frames(test["before"])
            post, after = sum_frames(test["after"])
            extra = test.get("holdout", {})
            old = extra.get("profile", {})
            observations = extra.get("residual", {})
            require(
                post == 0 and observations.get("conflict_pixels", 0) == 0, n + " residual finish conflict"
            )
            if is_edit:
                require(
                    p["intermediate_sha256"] == test["base"]
                    and (pre > post or n in improved)
                    and bool(p.get("steps")) == (n in improved)
                    and old["min_iou"] == 1
                    and old["pixels_over_threshold"] == 0
                    and old["lost"] == old["added"] == 0,
                    n + " surface validation",
                )
                check_support(n, v, extra["support"])
                require(
                    old["cameras"] == (144 if v["kind"] == "bridge" else 96)
                    and old["resolution"] == 384
                    and old["depth_threshold_m"] == 0.001
                    and old["max_depth_delta_m"] <= 0.001
                    and observations["conflict_pixels"] == 0,
                    n + " incomplete depth study",
                )
            rows.append(
                [
                    project,
                    n,
                    test["initial"],
                    test["final"],
                    int(is_edit),
                    test["contacts"],
                    pre,
                    post,
                    peak,
                    after,
                    old.get("cameras"),
                    observations.get("conflict_pixels"),
                    observations.get("peak_fraction"),
                    old.get("min_iou"),
                    old.get("pixels_over_threshold"),
                    extra.get("support", {}).get("after", {}).get("probes"),
                    (p or {}).get("hidden_removed"),
                    test["base"],
                    test["verified"],
                ]
            )
    require(len(rows) - 1 == len(book["bodies"]) == 3 * len(build["families"]), "Body evidence scope")
    return rows


def check_physical(raw, shown, plan):
    if shown is raw:
        return
    valid = set(correspondence(raw, shown))
    used = set(plan.get("hidden", []))
    for parents, above in plan.get("cuts", []):
        used.update(parents)
        used.update(above)
    require(used.issubset(valid), "Adjusted an expanded alpha face")


def audit_fragments(raw, stem, plan, texture, path, windows):
    """Rebuild the unbudgeted partition and recheck the culled faces."""
    from surface_review import holdouts
    from surface_reserve import invisible
    from surface_split import Body

    original = dict(plan, after=plan["partition_sha256"])
    ids = original.pop("hidden_fragments")
    untrimmed = replace(raw, stem, original)[0]
    mesh = read_mesh(untrimmed)
    shown, _ = image_of(mesh, path, texture)
    eligible = invisible(
        Body(untrimmed, mesh), shown, [], windows, len(mesh.sizes), extra_views=holdouts(False)
    )
    require(set(ids).issubset(eligible), "An interior reserve face was visible")
    return shown


def body_check(source, output, rows, stem, plan, folder):
    def fetch(name):
        buf = (output / folder / (name + ".fbx")).read_bytes()
        require(sha(buf) == rows["meshes"][name]["output_sha256"], "Stale geometry " + name)
        return buf

    after = fetch(stem)
    before = (source / folder / (stem + ".fbx")).read_bytes()
    mesh = read_mesh(before)
    compact = rows["kind"] == "bridge"
    texture = rows["textures"][stem + "_BaseColor.png"]
    path = output / check_name(texture["path"])
    require(sha(path.read_bytes()) == texture["output_sha256"], "Base colour changed")
    shown, rgb = image_of(mesh, path, texture)
    pairs = oriented(shown)
    scores = sample(shown, rgb, compact, pairs)[2] if len(pairs) else []
    data = dict(
        base=sha(before),
        verified=sha(after),
        contacts=len(pairs),
        before=scores,
        initial=len(mesh.sizes),
        final=len(mesh.sizes),
        after=scores,
    )
    if not plan:
        require(before == after, "Unregistered mesh changes")
    else:
        primary = plan.get("primary", plan)
        if primary:
            check_physical(mesh, shown, primary)
        if "precision" in plan:
            stage = replace(before, stem, primary)[0] if primary else before
            for step in plan["precision"]:
                raw = read_mesh(stage)
                visible, _ = image_of(raw, path, texture)
                check_physical(raw, visible, step)
                stage = replace(stage, stem, step)[0]
            require(stage == after, "Cannot reproduce perspective endpoint")
        binary, profile, details = replace(before, stem, plan)
        require(
            binary == after
            and profile == rows["meshes"][stem]["after"]
            and details == rows["meshes"][stem]["details"]["surface_finish"],
            "Plan differs " + stem,
        )
        candidate = read_mesh(after)
        if texture["after"].get("clipped"):
            from cutouts import displayed
            from PIL import Image

            with Image.open(path) as image:
                candidate = displayed(candidate, texture, image)
        end = sample(candidate, rgb, compact)[2]
        window = stem + "_Win"
        windows = [read_mesh(fetch(window))] if window in rows["meshes"] else []
        if primary and "hidden_fragments" in primary:
            from surface_review import profile as compare
            from surface_plan import angles
            from retopology import backing

            prior = audit_fragments(before, stem, primary, texture, path, windows)
            intermediate = candidate
            if "precision" in plan:
                endpoint = read_mesh(replace(before, stem, primary)[0])
                intermediate, _ = image_of(endpoint, path, texture)
            backing(prior, intermediate, windows)
            for resolution, views in angles(False):
                check = compare(prior, intermediate, views, resolution, 1.0e-5)
                require(check["max_changed_fraction"] == 0, "Fragment affects projected geometry")
        data.update(
            final=profile["triangles"], after=end, holdout=inspect(shown, candidate, rgb, windows, compact)
        )
    return data


def audit(root, source, output, dest, perspectives=None):
    build = parse((root / "build.json").read_bytes())
    validate_scope(root, build)
    validate(build)
    project = build["project"]
    plans = manifest(project, build["revision"])
    book = dict(project=project, revision=build["revision"], plan=build["body_plan"], bodies={})
    require(not dest.exists() and not dest.is_symlink(), "Choose a fresh measurement file")
    for source_tree in (root, source, output):
        require(not dest.resolve().is_relative_to(source_tree.resolve()), "Keep measurements outside inputs")
    if perspectives:
        from perspective_audit import perspective_rows

        book["perspectives"] = parse(perspectives.read_bytes())
        placements = (root / "assemblies.json").read_bytes() if project in ("Skybridge", "Chicago") else None
        perspective_rows(build, book["perspectives"], placements)
    require(
        perspectives or not any("precision" in plan for plan in plans.values()), "Missing perspective proof"
    )
    for asset, info in build["families"].items():
        folder = check_name(info["directory"])
        for level in LEVELS:
            stem = asset + level
            row = body_check(source, output, info, stem, plans.get(stem), folder)
            book["bodies"][stem] = row
        print(project, asset, len(book["bodies"]), flush=True)
    summary = finish_rows(build, book)
    write_once(dest, (json.dumps(book, sort_keys=True, indent=2) + "\n").encode())
    print(
        "Retested",
        len(summary) - 1,
        "bodies. Conflict samples before, after, additional",
        *(sum(row[i] or 0 for row in summary[1:]) for i in (6, 7, 11)),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    cli.add_argument("bodies", type=Path)
    cli.add_argument("project_root", type=Path)
    cli.add_argument("measurements", type=Path)
    cli.add_argument("--perspectives", type=Path)
    args = cli.parse_args()
    audit(args.evidence, args.bodies, args.project_root, args.measurements, args.perspectives)
