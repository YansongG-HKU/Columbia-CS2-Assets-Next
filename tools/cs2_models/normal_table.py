"""Bind per-corner orientation measurements to each delivered FBX. Standard library only."""

import csv
from functools import lru_cache
import io
from math import sin, radians
from pathlib import Path

from pack import parse, require, sha
from precision_table import IDENTITY, precision_entries

CLEARANCE = sin(radians(1))
ADJUSTMENTS = ["negative_input", "grazing_reserve", "changed_normals", "changed_faces", "rebuilt_frames"]
COLUMNS = IDENTITY + ["corners", "minimum_dot", "minimum_dot32", "blender_minimum_dot"] + ADJUSTMENTS


@lru_cache(maxsize=1)
def recipes():
    return parse(Path(__file__).with_name("corner-normals.json").read_bytes())


def counts(note):
    if note is None:
        return [0] * len(ADJUSTMENTS)
    return [
        note["negative"],
        note["reserve"],
        note["corners"],
        note["faces"],
        note["corners"] if note["tangent"] else 0,
    ]


def compare_counts(rows, precision):
    """Validate both CSV tables first, then bind the counts by full export identity."""
    sizes = {tuple(row[k] for k in IDENTITY): int(row["triangles"]) * 3 for row in precision}
    require(len(rows) == len(precision) == len(sizes) and sizes, "Precision and normal coverage")
    for row in rows:
        key = tuple(row[k] for k in IDENTITY)
        require(sizes.pop(key, None) == int(row["corners"]), "Corner count differs from triangle count")


def verify_table(rows, expected):
    found = {}
    for row in rows:
        require(list(row) == COLUMNS, "Unexpected orientation columns")
        project, group, path = (row[k] for k in IDENTITY[:3])
        key = project, group, path
        require(key not in found, "Repeated corner result")
        found[key] = row["output_sha256"]
        n = int(row["corners"])
        require(n > 0 and n % 3 == 0, "Expected triangle corners")
        require(
            all(CLEARANCE < float(row[name]) <= 1 + 1.0e-9 for name in ("minimum_dot", "minimum_dot32"))
            and 0 < float(row["blender_minimum_dot"]) <= 1 + 1.0e-9,
            "Insufficient corner clearance",
        )
        actual = [int(row[k]) for k in ADJUSTMENTS]
        note = None if group else recipes().get(Path(path).stem)
        require(actual == counts(note), "Unregistered corner edits " + path)
        wrong, reserve, changed, faces, frames = actual
        require(
            0 <= wrong <= wrong + reserve <= changed <= n
            and 0 <= faces <= changed <= 3 * faces <= n
            and frames in (0, changed),
            "Corner count mismatch",
        )
        if note:
            require(note.get("finished", note["after"]) == found[key], "Wrong oriented FBX " + path)
    require(found == expected, "Missing or stale normal measurements")


def required(doc):
    """Historical checkpoint downloads predate this table and use other body hashes."""

    def last(stem):
        recipe = recipes().get(stem, {})
        return recipe.get("finished", recipe.get("after"))

    return any(
        Path(k).suffix == ".fbx" and v["sha256"] == last(Path(k).stem) for k, v in doc["files"].items()
    )


def summary(raw, doc, study, precision_raw):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    rows = list(reader)
    require(reader.fieldnames == COLUMNS and rows, "Empty orientation report")
    verify_table(rows, precision_entries(doc, study))
    compare_counts(rows, list(csv.DictReader(io.StringIO(precision_raw.decode("utf-8-sig"), newline=""))))
    return dict(
        table_sha256=sha(raw),
        meshes=len(rows),
        edits=sum(int(r["changed_normals"]) > 0 for r in rows),
        **{k: sum(int(r[k]) for r in rows) for k in ["corners", *ADJUSTMENTS]},
        **{
            k: min(float(r[k]) for r in rows) for k in ["minimum_dot", "minimum_dot32", "blender_minimum_dot"]
        },
    )
