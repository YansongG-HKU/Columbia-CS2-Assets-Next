"""Verify the offline preview set before exposing links in the report."""

from pathlib import Path
from pack import parse, sha, require, check_name


def runtime(site):
    files = parse((site / "runtime.json").read_bytes())
    require(files.keys() == {"orbit.js", "orbit.css", "THREE-LICENSE.txt"}, "Viewer dependency list")
    for name, digest in files.items():
        require(sha((site / name).read_bytes()) == digest, "Missing or different runtime " + name)
    return files


def attach(home, projects, models, groups):
    import orbit_groups

    site = home / "spatial"
    raw = (site / "pages.json").read_bytes()
    pages = parse(raw)
    qa = parse((site / "validation.json").read_bytes())
    package = parse((Path(__file__).with_name("viewer") / "package.json").read_bytes())
    require(
        qa["index"] == sha(raw) and qa["validator"] == package["devDependencies"]["gltf-validator"],
        "Different glTF validation input or validator version",
    )
    require(pages["runtime"] == runtime(site), "Different viewer runtime")
    sources = {
        p: {n: sha((home / p / n).read_bytes()) for n in ("build.json", "exposure.json")} for p in projects
    }
    for project in projects:
        if project in orbit_groups.PROJECTS:
            sources[project].update(orbit_groups.layers(home / project))
    require(sources == pages["sources"], "Outdated viewer evidence")
    keys = {m["id"] for m in models}
    require(
        len(keys) == len(models) and keys == set(pages["models"]) == set(qa["models"]),
        "Preview set differs from the import set",
    )
    import pane_contacts
    import pane_views
    import grade_view

    lines, sightlines = pane_views.table(home, pages)
    require(
        (home / "window-sightlines.csv").read_bytes() == lines and pages["sightlines_sha256"] == sha(lines),
        "Sight-line table drift",
    )
    grade, floors = grade_view.table(home, pages)
    require(
        (home / "ground.csv").read_bytes() == grade and pages["ground_sha256"] == sha(grade),
        "Grade table drift",
    )
    require(set(floors) == {m["id"] for m in models if m["kind"] == "building"}, "Building grade coverage")

    csv, cut_counts = pane_contacts.table(home, pages)
    require(
        (home / "window-crossings.csv").read_bytes() == csv and pages["window_crossings_sha256"] == sha(csv),
        "Window line summaries changed",
    )
    required = {"a0", "a1", "a2", "b0", "b1", "b2"}
    for m in models:
        key = m["id"]
        info = pages["models"][key]
        result = qa["models"][key]
        path = check_name("spatial/" + key + ".html")
        file = home / path
        require(
            path == info["path"]
            and file.resolve().is_relative_to(site.resolve())
            and file.stat().st_size == info["bytes"]
            and sha(file.read_bytes()) == info["sha256"] == result["sha256"],
            "Different offline page " + key,
        )
        require(set(info["stages"]) == set(result["frames"]) == required, "Incomplete review views " + key)
        for label, stage in result["frames"].items():
            counts = m["allBefore"] if label[0] == "b" else m["all"]
            require(
                stage["sha256"] == info["stages"][label]
                and stage["errors"] == 0
                and stage["warnings"] == 0
                and stage["triangles"] == counts[int(label[1])],
                "Preview or validation drift " + key + " " + label,
            )
        if "windowCuts" in m:
            require(cut_counts[key] == m["windowCuts"], "Window crossing count drift")
        if key in floors:
            main = floors[key]["a0"]
            pl = m["plot"]["placement"]
            require(
                main["flat"] == pl["terrain_plane_faces"]
                and main["down"] == pl["downward_ground_faces"]
                and main["crossing"] == pl["plane_crossings"],
                "Grade disagrees with model assessment",
            )
            require("ground" not in m or m["ground"] == floors[key], "Changed grade summary")
            m["ground"] = floors[key]
        else:
            require("ground" not in m, "Unexpected ground overlay")
        require(
            sightlines[key].keys() == cut_counts[key].keys()
            and ("sightlines" not in m or m["sightlines"] == sightlines[key]),
            "Window sight lines changed",
        )
        m["sightlines"] = sightlines[key]
        m["windowCuts"] = cut_counts[key]
        m["orbit"] = path
    orbit_groups.attach(home, projects, pages, qa, groups)
