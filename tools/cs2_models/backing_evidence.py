"""Validate exact equal-distance front/back events without changing raw hit statistics."""

import math
from pack import require

TIE_M = 1e-10


def validate(support, probes):
    """For differing first normals, demand both faces on both meshes at the same depth."""
    left, right = support["before"], support["after"]
    indexed = []
    untied = []
    for row in (left, right):
        require(
            row["probes"] == probes
            and type(row["hits"]) is int
            and type(row["backfaces"]) is int
            and 0 <= row["backfaces"] <= row["hits"] <= probes,
            "Invalid window summary",
        )
        by_id = {}
        for event in row.get("coincident", []):
            k = event["probe"]
            f, b = event["front"], event["back"]
            require(
                type(k) is int
                and 0 <= k < probes
                and k not in by_id
                and type(f) is int
                and type(b) is int
                and min(f, b) >= 0
                and f != b
                and type(event["first_front"]) is bool,
                "Unexpected paired hit",
            )
            by_id[k] = event
        others = row["backfaces"] - sum(not v["first_front"] for v in by_id.values())
        require(0 <= others <= row["hits"] - len(by_id), "Impossible window counts")
        indexed.append(by_id)
        untied.append(others)
    require(
        left["hits"] == right["hits"] and indexed[0].keys() == indexed[1].keys() and untied[0] == untied[1],
        "Window support changed",
    )
    for k, a in indexed[0].items():
        b = indexed[1][k]
        distances = [e[field] for e in (a, b) for field in ("front_m", "back_m")]
        require(
            a["first_front"] != b["first_front"]
            and all(type(d) in (int, float) and d >= 0 and math.isfinite(d) for d in distances)
            and max(distances) - min(distances) <= TIE_M,
            "Distinct wall depths",
        )
    return len(indexed[0])


def collect(book):
    events = {}
    for kind, rows in [
        ("complete", book["bodies"]),
        ("supplement", book.get("perspectives", {}).get("bodies", {})),
    ]:
        for name, record in rows.items():
            layer = record["holdout"] if "holdout" in record else record
            support = layer.get("support")
            if not support or not any("coincident" in r for r in support.values()):
                continue
            events.setdefault(kind, {})[name] = dict(
                before_sha256=record["base" if kind == "complete" else "baseline"],
                after_sha256=record["verified"],
                support=support,
            )
    return events


def verify_events(events, payload):
    from pathlib import PurePosixPath
    import re

    names = {}
    for path, v in payload["files"].items():
        if path.endswith(".fbx"):
            stamp = PurePosixPath(path).stem
            require(stamp not in names, "Duplicate model name in window proof")
            names[stamp] = v["sha256"]
    require(events and events.keys() <= {"complete", "supplement"}, "Unknown equal-depth check")
    for group in events.values():
        require(group, "Empty window proof")
        for name, entry in group.items():
            require(
                name in names
                and name + "_Win" in names
                and entry["after_sha256"] == names[name]
                and re.fullmatch("[a-f0-9]{64}", entry["before_sha256"])
                and entry["before_sha256"] != entry["after_sha256"],
                "Window proof version mismatch",
            )
            data = entry["support"]
            require(validate(data, data["before"]["probes"]) > 0, "No equal-depth hits")
