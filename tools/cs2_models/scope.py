"""A recoverable build may explicitly exclude just one unlocated archival prop."""

import json
from pack import parse, require, sha, check_paths

CAMPUS = "699f37093bc78d1172a2c880853b0f6d20cf1a0f"
ASSET = "Rosenwald_GeologistMotto"
FOLDER = "batch05/" + ASSET + "/"
CHECKPOINT = "9e48a6fb373441017e819efc1864b8302be27c617ab980c8bf9a11bab9bab2e7"
ORIGINALS = {FOLDER + ASSET + suffix for suffix in (".fbx", "_LOD1.fbx", "_LOD2.fbx", "_BaseColor.png")}


def select_inputs(root, record, project, withhold=False):
    expected = record["expected"]
    require(expected, "Empty manifest")
    check_paths(expected)
    recovery = parse((root / "recovery.json").read_bytes())
    require(
        record["commit"] == recovery["commit"] and not recovery["unavailable"],
        "Unresolved revision or missing source archives",
    )
    if record["commit"] == CAMPUS:
        require(
            project == "Chicago"
            and sha(json.dumps(expected, sort_keys=True, separators=(",", ":")).encode()) == CHECKPOINT,
            "Unexpected campus manifest",
        )
    if not withhold:
        require(record["complete"] and not record["pending"], "Resolve missing hashes before full build")
        if record["commit"] == CAMPUS:
            require(
                recovery.get("complete") is True and recovery.get("missing") == {},
                "Refresh the campus recovery before including the prop",
            )
            for name, digest in expected.items():
                if name.startswith(FOLDER):
                    path = root / "reference" / name
                    require(
                        path.is_file() and sha(path.read_bytes()) == digest, "Unverified prop file " + name
                    )
        return expected, {}
    require(
        project == "Chicago" and record["commit"] == CAMPUS and not record["complete"],
        "Withholding is specific to one incomplete campus revision",
    )
    pending = set(record["pending"])
    require(
        pending == ORIGINALS
        and set(recovery["missing"]) == pending
        and all(recovery["missing"][p]["sha256"] == expected[p] for p in pending),
        "Missing members differ from known prop gap. Re-evaluate recovery.",
    )
    blocked = {k: v for k, v in expected.items() if k.startswith(FOLDER)}
    for k, v in blocked.items():
        path = root / "reference" / k
        if k in pending:
            require(not path.exists(), "New input found. Refresh recovery before excluding prop.")
        else:
            require(path.is_file() and sha(path.read_bytes()) == v, k)
    selected = {k: v for k, v in expected.items() if k not in blocked}
    # Removing the entire folder here also makes alias resolution reject
    # any other consumer trying to read a shared map from that folder.
    return selected, {ASSET: {"files": blocked, "missing": sorted(pending), "reason": "missing_source"}}


def validate_scope(root, build):
    """Disallow filtered, interrupted, partial or stale builds in published reports."""
    from pipeline import groups

    record = parse((root / "inputs.json").read_bytes())
    require(not build["pending"] and build.get("scope_complete") is True, "Unresolved build")
    selected, withheld = select_inputs(root, record, build["project"], bool(build.get("withheld")))
    require(
        record["commit"] == build["revision"]
        and record["origin"] == build["basis"]
        and record["complete"] == build["source_complete"]
        and withheld == build["withheld"],
        "Build and recovery disagree",
    )
    assets = {asset: (folder, set(stems)) for folder, asset, stems in groups(selected)}
    require(assets.keys() == build["families"].keys(), "Assets missing or unexpectedly present")
    for k, (folder, stems) in assets.items():
        family = build["families"][k]
        require(family["directory"] == folder and family["asset"] == k and set(family["meshes"]) == stems, k)
        for name, mesh in family["meshes"].items():
            require(mesh["input_sha256"] == selected[f"{folder}/{name}.fbx"], name)
        for row in family["textures"].values():
            source = row.get("input_path", row["path"])
            if source != row["path"]:
                from quadrangle import HASHES, BASE

                role = row["after"]["role"]
                from projected import derived

                quad = (
                    family["asset"] in HASHES
                    and role in ("Emissive", "ControlMask")
                    and row["path"] == BASE + role + ".png"
                    and source.endswith("/BakerDining_LOD2_" + role + ".png")
                )
                local = derived(family["asset"], role, source, row["path"], folder)
                require(
                    (quad or local) and source in selected and row["path"] not in selected,
                    "Unexpected derived atlas path",
                )
            require(
                row["input_sha256"] == selected.get(source)
                and (not withheld or not row["path"].startswith(FOLDER)),
                row["path"],
            )
    return record
