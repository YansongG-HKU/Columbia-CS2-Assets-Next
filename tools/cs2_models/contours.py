"""Render the least similar silhouette of each measured LOD in its actual comparison frame."""

import argparse
from io import BytesIO
import json
from pathlib import Path

from pack import parse, require, sha, check_name

SETS = {"whole": "assembly_silhouettes", "body": "body_silhouettes"}
LEVELS = ("LOD1", "LOD2")
COLORS = (245, 248, 247, 46, 102, 183, 198, 85, 30, 26, 81, 73)
SIZE = 256
HEAD = [
    "project",
    "asset",
    "lod",
    "scope",
    "views",
    "min_iou",
    "mean_iou",
    "worst_azimuth_deg",
    "worst_elevation_deg",
    "main_only_pixels",
    "lod_only_pixels",
    "overlap_pixels",
    "image",
    "sha256",
]


def image_path(project, asset, level, scope):
    return check_name(f"contours/{project}/{asset}-{level}-{scope}.png")


def encode(first, second):
    """One bit per mask. Flip bottom-up raster rows to the screen orientation."""
    import numpy as np
    from PIL import Image

    require(
        first.shape == second.shape == (SIZE, SIZE) and first.dtype == second.dtype == bool,
        "Mask dimensions or type",
    )
    mask = (first.astype(np.uint8) + 2 * second.astype(np.uint8))[::-1].copy()
    image = Image.frombytes("P", (SIZE, SIZE), mask.tobytes())
    image.putpalette(bytes(COLORS))
    output = BytesIO()
    image.save(output, "PNG", bits=2, compress_level=9)
    raw = output.getvalue()
    with Image.open(BytesIO(raw)) as reopened:
        require(
            reopened.size == image.size
            and reopened.mode == "P"
            and reopened.getpalette() == list(COLORS)
            and np.array_equal(np.asarray(reopened), mask),
            "Lossy silhouette",
        )
    return raw, list(map(int, np.bincount(mask.ravel(), minlength=4)[1:]))


def validate(row, project, asset, level, scope, baseline):
    """Reconstruct each score from disjoint pixel counts. Stop on stale labels or angles."""
    require(
        row["image"] == image_path(project, asset, level, scope)
        and row["scope"] == scope
        and row["level"] == level
        and row["stats"] == baseline,
        "Contour label or score mismatch",
    )
    stats = row["stats"]
    counts = row["pixels"]
    require(
        stats["views"] == 24
        and stats["worst_azimuth"] in range(0, 360, 45)
        and stats["worst_elevation"] in (0, 35, 70)
        and 0 <= stats["min_iou"] <= stats["mean_iou"] <= 1,
        "Unexpected camera coverage",
    )
    require(
        len(counts) == 3
        and all(type(n) is int and n >= 0 for n in counts)
        and 0 < sum(counts) <= SIZE**2
        and round(counts[2] / sum(counts), 6) == stats["min_iou"],
        "Pixel count disagrees with minimum score",
    )


def measure(home, project):
    from assessment import silhouette, tier_loader, visible_tiers
    from textures import write_once
    from scope import validate_scope

    root = home / check_name(project)
    ready = home / "Ready" / project
    source = (root / "build.json").read_bytes()
    assessment = (root / "assessment.json").read_bytes()
    build = parse(source)
    reference = parse(assessment)
    validate_scope(root, build)
    require(build["project"] == project and build["families"].keys() == reference.keys(), "Scope")
    book = dict(project=project, build=sha(source), assessment=sha(assessment), models={})
    for asset, info in build["families"].items():
        rows = []
        for suffix, _, level, current, _ in visible_tiers(info, ready, *tier_loader(info, ready)):
            if not suffix:
                main = current
                continue
            for scope, field in SETS.items():
                sample = []
                stop = 1 if scope == "body" else None
                scores = silhouette(main[:stop], current[:stop], res=SIZE, capture=sample)
                raw, pixels = encode(*sample)
                row = dict(
                    level=level,
                    scope=scope,
                    stats=scores,
                    pixels=pixels,
                    image=image_path(project, asset, level, scope),
                    sha256=sha(raw),
                )
                validate(row, project, asset, level, scope, reference[asset][field][level])
                write_once(home / row["image"], raw)
                rows.append(row)
        book["models"][asset] = rows
        print(project, asset, len(rows), flush=True)
    write_once(
        home / "contours" / project / "summary.json",
        (json.dumps(book, sort_keys=True, indent=2) + "\n").encode(),
    )


def rows_for(book, project, source, assessment, models):
    """Bind the index, CSV and direct viewer links to the same project evidence."""
    require(
        book["project"] == project and book["build"] == sha(source) and book["assessment"] == sha(assessment),
        "Stale measurements for " + project,
    )
    reference = parse(assessment)
    require(
        set(book["models"]) == set(reference) == {m["asset"] for m in models if m["p"] == project},
        "Missing contours",
    )
    for m in models:
        if m["p"] != project:
            continue
        asset = m["asset"]
        data = book["models"][asset]
        require(
            [(r["level"], r["scope"]) for r in data] == [(i, k) for i in LEVELS for k in SETS],
            "Incomplete contour coverage",
        )
        require("contours" not in m or m["contours"] == data, "Different viewer measurements")
        m["contours"] = data
        for row in data:
            scope = row["scope"]
            level = row["level"]
            s = row["stats"]
            validate(row, project, asset, level, scope, reference[asset][SETS[scope]][level])
            yield [
                project,
                asset,
                level,
                scope,
                s["views"],
                s["min_iou"],
                s["mean_iou"],
                s["worst_azimuth"],
                s["worst_elevation"],
                *row["pixels"],
                row["image"],
                row["sha256"],
            ]


def attach(home, projects, models):
    rows = [HEAD]
    for p in projects:
        raw = (home / "contours" / p / "summary.json").read_bytes()
        for row in rows_for(
            parse(raw),
            p,
            (home / p / "build.json").read_bytes(),
            (home / p / "assessment.json").read_bytes(),
            models,
        ):
            require(sha((home / row[-2]).read_bytes()) == row[-1], "Unexpected outline image")
            rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    parser.add_argument("projects", nargs="+")
    args = parser.parse_args()
    for project in args.projects:
        measure(args.home, project)
