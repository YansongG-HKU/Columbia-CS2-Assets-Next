"""Account for body and submeshes without attributing a body-only target to the whole model."""

from pack import require

LEVELS = ("Main", "LOD1", "LOD2")
PARTS = ("body", "Win", "Gls", "Gra", "Wat")
HEAD = [
    "project",
    "asset",
    "kind",
    "tier",
    *(stage + "_" + key for stage in ("input", "candidate") for key in (*PARTS, "total")),
]


def cost_tags(kind, body, whole):
    """Flag whole-model counts for inspection without changing the body-only budget verdict."""
    tags = ["extras"] if whole[2] > 2 * body[2] else []
    if kind == "building":
        if whole[1] * 2 >= whole[0]:
            tags.append("totalMid")
        if whole[2] > 500:
            tags.append("totalFar")
    return tags


def breakdown(family):
    """Check exact Blender-exported member names, including asset names that contain underscores."""
    name = family["asset"]
    meshes = family["meshes"]
    remaining = set(meshes)
    result = []
    for index, suffix in enumerate(("", "_LOD1", "_LOD2")):
        body = name + suffix
        keys = [body, *(body + "_" + part for part in PARTS[1:])]
        remaining.difference_update(keys)
        amounts = []
        for stage, prefix in (("before", "original_"), ("after", "")):
            values = [meshes[k][stage]["triangles"] if k in meshes else 0 for k in keys]
            require(
                body in meshes
                and all(type(v) is int and v > 0 for k, v in zip(keys, values, strict=True) if k in meshes)
                and values[0] == family[prefix + "body"][index]
                and sum(values) == family[prefix + "total"][index],
                "Unexpected LOD totals for " + body,
            )
            amounts.append(values)
        result.append(amounts)
    require(not remaining, "Unclassified submesh for " + name)
    return result


def by_member(family, project, precise):
    """Cross-check all delivered members against independently decoded FBX counts."""
    for stem, mesh in family["meshes"].items():
        path = family["directory"] + "/" + stem + ".fbx"
        key = (project, "", path, mesh["output_sha256"])
        require(precise.pop(key, None) == mesh["after"]["triangles"], "FBX measurements differ " + path)


def export(models):
    rows = [HEAD]
    for m in models:
        for i, (label, values) in enumerate(zip(LEVELS, m["lodParts"], strict=True)):
            (source, candidate) = values
            require(
                len(source) == len(candidate) == len(PARTS)
                and source[0] == m["before"][i]
                and candidate[0] == m["body"][i]
                and sum(source) == m["allBefore"][i]
                and sum(candidate) == m["all"][i],
                "Invalid report totals " + m["id"],
            )
            rows.append(
                [m["p"], m["asset"], m["kind"], label, *source, sum(source), *candidate, sum(candidate)]
            )
    return rows
