"""Offline assemblies reuse exact candidate GLB and PNG blocks. No geometry is re-exported."""

from collections import Counter
import math

from pack import parse, sha, require, check_name

LEVELS = ("", "_LOD1", "_LOD2")
PROJECTS = {"Chicago": 18, "Skybridge": 11}


def layout(doc, key):
    """Use the same row-vector yaw and tier-specific offsets as the static render."""
    from assemblies import offset
    from assembly_offsets import COLUMNS

    g = doc["groups"][key]
    source = g.get("instances") or [dict(row, asset=k) for k, row in g["members"].items()]
    placed = []
    for row in source:
        model = check_name(row["asset"])
        name = row.get("id", model)
        q = row["quarter_turns"]
        require("/" not in model and name and type(q) is int, "Invalid placement")
        placed.append(
            dict(model=model, label=name, yaw=q, positions=[offset(row, t).tolist() for t in LEVELS])
        )
    require(len({r["label"] for r in placed}) == len(placed) >= 2, "Missing or duplicate placement")
    marks = []
    for entry in doc.get("residuals", []):
        r = dict(zip(COLUMNS, entry, strict=True))
        if r["group"] != key:
            continue
        point = [r["scene_" + d + "_m"] for d in "xyz"]
        require(
            r["asset"] in g["members"]
            and r["scene_sha256"] == g["sha256"]
            and all(math.isfinite(v) for v in point),
            "Invalid comparison vertex",
        )
        marks.append(
            dict(
                model=r["asset"],
                point=point,
                mm=round(r["candidate_gap_m"] * 1000, 3),
                original=round(r["original_gap_m"] * 1000, 3),
                index=r["vertex_index_0_based"],
            )
        )
    if "members" in g:
        require(
            len(marks) == sum(m["points"] - m["surface_matched"] for m in g["members"].values()),
            "Missing source scene residuals",
        )
    return dict(members=placed, marks=marks)


def aggregate(members, sources):
    counts = Counter()
    local = hidden = 0
    for item in members:
        src = sources[item["model"]]
        hidden += len(src["hidden"])
        local += len(src["local"])
        for mesh in src["meshes"]:
            counts[mesh["kind"]] += mesh["triangles"]
    require(counts["Body"] > 0, "Empty assembly")
    return dict(
        meshes=[dict(kind=k, triangles=v) for k, v in sorted(counts.items())],
        hiddenCount=hidden,
        localCount=local,
    )


def layers(folder):
    return {
        name: sha((folder / name).read_bytes())
        for name in ["assemblies.json", "assembly-joins.json"]
        + (
            ["joint-points.json", "joint-readback.json"]
            if folder.name == "Chicago"
            else ["bridge-paths.csv", "bridge-paths.json"]
        )
    }


def joins_info(g):
    tiers = []
    for level in LEVELS:
        row = g["layers"][level or "Main"]
        tiers.append(
            dict(
                before=row["before"]["conflict"],
                after=row.get("after", row["before"])["conflict"],
                samples=row.get("samples", []),
                names=list(row["edits"]),
            )
        )
    return tiers


def describe(doc, key, study):
    placed = layout(doc, key)
    joins = joins_info(study["groups"][key])
    if any(r["names"] for r in joins):
        placed["joins"] = joins
    if key in doc.get("residual_context", {}):
        context = doc["residual_context"][key]
        placed["context"] = dict(target=context["witness"], check=context["candidate"])
    return placed


def generate(home, project, build, catalog, record, write_page, cache):
    from model_report import NAMES
    from assembly_export import reviewed
    from orbit_data import prepare

    folder = home / project
    study = reviewed(folder)
    doc = parse((folder / "assemblies.json").read_bytes())
    require(
        doc["revision"] == build["revision"]
        and doc["build_sha256"] == record["sources"][project]["build.json"]
        and len(doc["groups"]) == PROJECTS[project]
        and set(doc["groups"]) == set(study["groups"]),
        "Outdated placement ledger",
    )
    paths = {}
    if project == "Skybridge":
        from bridge_paths import evidence

        paths = evidence(home, create=True)
    record["sources"][project].update(layers(folder))
    for key, g in doc["groups"].items():
        require(key not in record["groups"] and "/" not in check_name(key), "Unexpected group name")
        placed = describe(doc, key, study)
        if key in paths:
            placed["paths"] = paths[key]
        members = placed["members"]
        blocks = {}
        frames = {}
        stages = {}
        for tag in ("a0", "a1", "a2") + (("q0", "q1", "q2") if "joins" in placed else ()):
            sources = {}
            idx = int(tag[1])
            ref = "a" + tag[1]
            edits = study["groups"][key]["layers"][LEVELS[idx] or "Main"]["edits"] if tag[0] == "q" else {}
            for name in sorted({x["model"] for x in members}):
                parts, files = catalog[name]
                item = parts[ref]
                binary = files[ref]
                if name in edits:
                    proof = edits[name]
                    path = folder / "joint-options" / key / proof["path"]
                    frame, glb = prepare(
                        cache, build["families"][name], home / "Ready" / project, None, idx, (path, proof)
                    )
                    require(
                        frame["recipe"]["texture"] == item["texture"] and not frame["preview_only_normals"],
                        "Different joint texture or preview normals",
                    )
                    item = dict(
                        item,
                        meshes=frame["recipe"]["meshes"],
                        glb=frame["glb_sha256"],
                        bytes=frame["unpacked"],
                    )
                    binary = (glb, frame["gzip_sha256"])
                sources[name] = dict(item, block=item["glb"])
                blocks[item["glb"]] = binary
                blocks[item["texture"]] = files[item["texture"]]
            stats = aggregate(members, sources)
            n = sum(row["triangles"] for row in stats["meshes"])
            differences = sum(row["triangles"] - row["original"] for row in edits.values())
            require(
                n == sum(build["families"][x["model"]]["total"][idx] for x in members) + differences,
                "Instance triangle count",
            )
            frames[tag] = dict(stats, sources=sources)
            stages[tag] = {name: v["glb"] for name, v in sources.items()}
        data = dict(
            id="Groups/" + key,
            asset=key,
            project=project,
            group=NAMES[project] + " · 组合",
            bounds=g["bounds_m"],
            frames=frames,
            assembly=placed,
        )
        receipt = write_page(home, data, blocks, stages)
        record["groups"][key] = receipt
        print(project, "group", key, len(members), receipt["bytes"], flush=True)


def descriptor(path):
    """Only read the JSON header. Embedded scripts and binary blocks stay inert."""
    marker = b'<script type="application/json" id="manifest">'
    with path.open("rb") as f:
        start = f.read(2**20)
    require(start.count(marker) == 1, "Unknown viewer header")
    raw, end, _ = start.split(marker, 1)[1].partition(b"</script>")
    require(end, "Truncated viewer header")
    return parse(raw)


def attach(home, projects, pages, qa, groups):
    from assembly_export import reviewed

    expected = {}
    paths = {}
    if "Skybridge" in projects:
        from bridge_paths import evidence

        paths = evidence(home)
    for project in projects:
        if project not in PROJECTS:
            continue
        raw = (home / project / "assemblies.json").read_bytes()
        doc = parse(raw)
        require(
            sha(raw) == pages["sources"][project]["assemblies.json"]
            and len(doc["groups"]) == PROJECTS[project],
            "Different assembly source",
        )
        study = reviewed(home / project)
        for key in doc["groups"]:
            require(key not in expected, "Duplicate group key")
            expected[key] = (project, doc, study)
    require(
        set(groups) == set(expected) == set(pages["groups"]) == set(qa["groups"]), "Incomplete assemblies"
    )
    for key, (project, doc, study) in expected.items():
        rec = pages["groups"][key]
        report = qa["groups"][key]
        rel = check_name("spatial/Groups/" + key + ".html")
        f = home / rel
        require(
            f.resolve().is_relative_to((home / "spatial").resolve())
            and rec["path"] == rel
            and f.stat().st_size == rec["bytes"]
            and sha(f.read_bytes()) == rec["sha256"] == report["sha256"],
            "Group page mismatch " + key,
        )
        page = descriptor(f)
        loc = describe(doc, key, study)
        if key in paths:
            loc["paths"] = paths[key]
        require(
            page["assembly"] == loc
            and page["bounds"] == doc["groups"][key]["bounds_m"]
            and page["project"] == groups[key]["project"] == project
            and page["id"] == "Groups/" + key
            and page["asset"] == key,
            "Wrong group or transforms",
        )
        tags = {"a0", "a1", "a2"} | ({"q0", "q1", "q2"} if "joins" in loc else set())
        require(
            set(rec["stages"]) == set(page["frames"]) == set(report["frames"]) == tags,
            "Missing assembly tier",
        )
        names = {item["model"] for item in loc["members"]}
        require(names == set(groups[key]["members"]), "Missing assembly member")
        originals = {
            name: descriptor(home / pages["models"][project + "/" + name]["path"])["frames"] for name in names
        }
        for tag, frame in page["frames"].items():
            sources = frame["sources"]
            ref = "a" + tag[1]
            intended = {name: dict(v[ref], block=v[ref]["glb"]) for name, v in originals.items()}
            layer = study["groups"][key]["layers"][LEVELS[int(tag[1])] or "Main"]
            edits = layer["edits"] if tag[0] == "q" else {}
            checks = report["frames"][tag]["validated"]
            require(set(checks) == set(edits), "Unverified assembly geometry")
            for name, edit in edits.items():
                item = sources[name]
                prior = intended[name]
                proof = checks[name]
                require(
                    prior["glb"] != item["glb"] == proof["sha256"]
                    and item["texture"] == proof["texture"]
                    and proof["errors"] == proof["warnings"] == 0
                    and proof["triangles"] == sum(r["triangles"] for r in item["meshes"]),
                    "Repaired GLB failed validation",
                )
                meshes = [
                    dict(m, sha256=edit["after"], triangles=edit["triangles"]) if m["kind"] == "Body" else m
                    for m in prior["meshes"]
                ]
                intended[name] = dict(
                    prior, meshes=meshes, glb=item["glb"], block=item["glb"], bytes=item["bytes"]
                )
            require(
                sources == intended and frame == dict(aggregate(loc["members"], sources), sources=sources),
                "Assembly diverged from single models",
            )
            ids = {name: s["glb"] for name, s in sources.items()}
            require(
                ids == rec["stages"][tag] == report["frames"][tag]["members"]
                and sum(m["triangles"] for m in frame["meshes"]) == report["frames"][tag]["triangles"],
                "Assembly QA mismatch",
            )
        require("orbit" not in groups[key] or groups[key]["orbit"] == rel, "Wrong assembly link")
        groups[key]["orbit"] = rel
