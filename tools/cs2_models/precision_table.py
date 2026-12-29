"""Check file coverage for both standalone and placement-specific FBX exports. Standard library only."""

from pack import require, sha


IDENTITY = ["project", "placement", "path", "output_sha256"]
REQUIRED = [
    "collapsed_position32",
    "inverted_position32",
    "collapsed_uv32",
    "inverted_uv32",
    "bad_normals",
    "missing_tangent_pairs",
]
METRICS = [
    "triangles",
    "smoothing_layers",
    "tangent_corners",
    "restored_corners",
    "shortest_edge_um",
    "minimum_altitude_um",
    "micro_triangles",
    "max_normal_length_error",
    *REQUIRED,
    "hypothetical_collapsed_uv16",
    "hypothetical_inverted_uv16",
]
COLUMNS = IDENTITY + METRICS


def passed(profile):
    require(all(profile[name] == 0 for name in REQUIRED), "Unsafe FBX array " + str(profile))


def verify_table(rows, expected):
    """Match one precision result to every delivered mesh and each optional placement edit."""
    result = {}
    for row in rows:
        require(list(row) == COLUMNS, "Unexpected precision columns")
        key = (row["project"], row["placement"], row["path"])
        require(key not in result, "Repeated precision entry")
        result[key] = row["output_sha256"]
        passed({name: int(row[name]) for name in REQUIRED})
        count = int(row["triangles"])
        directions = int(row["tangent_corners"])
        require(
            count > 0 and directions in (0, 3 * count) and 0 <= int(row["restored_corners"]) <= directions,
            "Invalid frame accounting",
        )
        require(
            float(row["minimum_altitude_um"]) > 0
            and float(row["shortest_edge_um"]) > 0
            and 0 <= float(row["max_normal_length_error"]) <= 1.0e-4,
            "Invalid geometry precision",
        )
        for field in ("micro_triangles", "hypothetical_collapsed_uv16", "hypothetical_inverted_uv16"):
            require(0 <= int(row[field]) <= count, "Invalid precision count")
    require(result == expected, "Missing or outdated precision results")


def precision_entries(doc, study=None):
    project = doc["project"]
    targets = {
        (project, "", path): row["sha256"] for path, row in doc["files"].items() if path.endswith(".fbx")
    }
    if project == "Chicago":
        from assembly_option import changes

        require(study is not None, "Expected assembly precision records")
        for path, edit in changes(study, doc).items():
            key = (project, path.split("/", 1)[0], edit["path"])
            require(key not in targets, "Duplicate placement")
            targets[key] = edit["after"]
    return targets


def precision_summary(raw, doc, study=None):
    import csv
    import io

    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    rows = list(reader)
    require(reader.fieldnames == COLUMNS, "Unexpected precision header")
    verify_table(rows, precision_entries(doc, study))

    def total(field):
        return sum(int(r[field]) for r in rows)

    return dict(
        table_sha256=sha(raw),
        meshes=len(rows),
        placements=sum(bool(r["placement"]) for r in rows),
        tangent_edits=sum(int(r["restored_corners"]) > 0 for r in rows),
        restored_corners=total("restored_corners"),
        micro_triangles=total("micro_triangles"),
        collapsed_uv16=total("hypothetical_collapsed_uv16"),
        inverted_uv16=total("hypothetical_inverted_uv16"),
    )
