"""Recover campus models not covered by the shared-texture overlays."""

from pathlib import PurePosixPath as P
import io
import csv
from pack import check_paths, parse, require, sha, ziprows

INDEX = "ASSET_FILE_INDEX_20261013.csv"
STAGE = "model-stage/20261224/"
EXTRA = "StageOnly/"
BASE = "IndexedSource/"
EMPTY_SETTINGS = b'{"sharedAssets":{}}\n'


def supplemental(tree, target, raw_root, unavailable, partial):
    """Match by full asset stem, never by substring or bytes alone."""
    entries = list(csv.DictReader(io.StringIO(tree.read(INDEX).decode("utf-8-sig"))))
    index = {r["path"]: r["sha256"].lower() for r in entries}
    check_paths(r["path"] for r in entries)
    roots = {P(n).parent.name: str(P(n).parent) for n in index if n.endswith("/settings.json")}
    active = {P(n).stem for n in target if n.endswith(".fbx")}
    additions = {}
    groups = {}
    material = {}
    for asset, folder in sorted(roots.items()):
        if asset in active:
            continue
        meta = f"{STAGE}{asset}/manifest.json"
        if meta in tree.entries:
            try:
                info = parse(tree.read(meta))
            except FileNotFoundError:
                if not partial:
                    raise
                unavailable.append(meta)
                continue
            require(info["asset"] == asset, meta)
            members = info["files"]
            check_paths(v["name"] for v in members)
            require(
                all(P(v["name"]).parent == P(".") and v["name"].endswith((".fbx", ".png")) for v in members),
                meta,
            )
            prefix = EXTRA + asset + "/"
            additions.update({prefix + v["name"]: v["sha256"] for v in members})
            groups[asset] = {
                "manifest": meta,
                "archive_sha256": info["sha256"],
                "files": len(members),
                "empty_settings_generated": True,
            }
            additions[prefix + "settings.json"] = sha(EMPTY_SETTINGS)
            material[prefix + "settings.json"] = EMPTY_SETTINGS
            try:
                pieces = []
                for row in info["parts"]:
                    part = tree.read(str(P(meta).parent / row["name"]))
                    require(len(part) == row["bytes"] and sha(part) == row["sha256"], meta)
                    pieces.append(part)
                data = b"".join(pieces)
                require(sha(data) == info["sha256"] and len(data) == info["size"], meta)
                require(
                    {n: sha(b) for n, b in ziprows(data)} == {v["name"]: v["sha256"] for v in members},
                    "Archive manifest drift " + meta,
                )
            except FileNotFoundError as exc:
                if not partial:
                    raise
                unavailable.append(str(exc))
        else:
            require(asset == "KentChemicalLaboratory", "Unexpected unstaged asset " + asset)
            prefix = BASE + asset + "/"
            members = [
                n
                for n in index
                if str(P(n).parent) == folder and n.endswith((".fbx", ".png", "/settings.json"))
            ]
            groups[asset] = {"manifest": INDEX, "folder": folder, "files": len(members)}
            for n in members:
                rel = prefix + P(n).name
                additions[rel] = index[n]
                if raw_root:
                    original = raw_root / n
                    require(original.resolve().is_relative_to(raw_root.resolve()), n)
                    data = original.read_bytes()
                    require(sha(data) == index[n], "Historical campus asset mismatch: " + n)
                    material[rel] = data
    if not partial:
        require(len(groups) == 16 and len(roots.keys() - active) == 16, "Campus coverage drift")
    return additions, groups, material
