"""Build a complete, separate Chicago group for one placement. Python standard library only.

Use *either* the Git quality directory or the QA directory from a verified
Chicago download. Keep all directory levels and use only the supplied poses.
"""

import argparse
from io import BytesIO
from pathlib import Path, PurePosixPath
import posixpath
import stat
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from pack import check_name, check_paths, parse, require, sha
from replay import create, file_bytes, safe, verify, LIMIT
from texture_bindings import aliases

ZIP = "assembly-options.zip"
READY_ZIP = "assembly-ready.zip"
LAYERS = ("Main", "_LOD1", "_LOD2")


def changes(book, doc):
    require(
        book["project"] == doc["project"] == "Chicago"
        and book["revision"] == doc["revision"]
        and book["editor"] == doc["editor"] == "untested",
        "Wrong assembly project",
    )
    result = {}
    for group, item in book["groups"].items():
        require("/" not in check_name(group) and set(item["layers"]) == set(LAYERS), "Incomplete assembly")
        for level, tier in item["layers"].items():
            require(tier.get("after", tier["before"])["conflict"] == 0, "Unresolved contact")
            for name, r in tier["edits"].items():
                member = item["placement"][name]
                stem = name + ("" if level == "Main" else level)
                rel = safe(member["directory"] + "/" + stem + ".fbx")
                require(
                    rel == r["path"]
                    and r["stem"] == stem
                    and r["asset"] == name
                    and doc["files"][rel]["sha256"] == r["before"] != r["after"]
                    and 0 < r["size"] < LIMIT,
                    "Mismatched standalone revision " + rel,
                )
                key = group + "/" + rel
                require(key not in result, "Duplicate replacement")
                result[key] = r
    check_paths(result)
    require(result, "No options")
    return result


def read_changes(data, expected):
    files = {}
    with ZipFile(BytesIO(data)) as src:
        check_paths(src.namelist())
        require(set(expected) == set(src.namelist()), "Assembly file set changed")
        for member in src.infolist():
            path = member.filename
            row = expected[path]
            require(
                member.compress_type in (ZIP_DEFLATED, ZIP_STORED)
                and not member.flag_bits & 1
                and not stat.S_ISLNK(member.external_attr >> 16)
                and member.file_size == row["size"] < LIMIT,
                "Unknown member format",
            )
            raw = src.read(member)
            require(sha(raw) == row["after"], "Assembly FBX mismatch " + path)
            files[path] = raw
    return files


def collect(placement, doc, ready):
    folders = set()
    for name, member in placement.items():
        d = check_name(member["directory"])
        require(PurePosixPath(d).name == name and d not in folders, "Wrong group membership")
        folders.add(d)
    paths = {p for p in doc["files"] if posixpath.dirname(p) in folders}
    for folder in folders:
        asset = posixpath.basename(folder)
        cfg = folder + "/settings.json"
        require(
            cfg in paths and all(folder + "/" + asset + s + ".fbx" in paths for s in ("", "_LOD1", "_LOD2")),
            "Missing model tier " + asset,
        )
        config = parse(file_bytes(ready, cfg))
        paths.update(aliases(folder, asset, config, doc["files"], explicit=True).values())
    check_paths(paths)
    return paths


def prepare(quality, ready, key, target):
    index = quality / "payload/index.json" if (quality / "payload").is_dir() else quality / "index.json"
    doc = parse(index.read_bytes())
    validation = parse((quality / "validation.json").read_bytes())
    require(
        doc["project"] == validation["project"] == "Chicago"
        and sha(index.read_bytes()) == validation["index_sha256"],
        "Project index changed",
    )
    verify(doc, ready)
    checks = validation["joints"]
    data = (quality / "assembly-joins.json").read_bytes()
    require(sha(data) == checks["report_sha256"], "Assembly report changed")
    book = parse(data)
    require(key in book["groups"], "Unknown assembly")
    config = book["groups"][key]
    payload = (quality / ZIP).read_bytes()
    require(sha(payload) == checks["overlay_sha256"], "Assembly archive changed")
    edits = read_changes(payload, changes(book, doc))
    selected = {k[len(key) + 1 :]: v for k, v in edits.items() if k.startswith(key + "/")}
    paths = collect(config["placement"], doc, ready)
    require(set(selected) <= paths and set(config["required"]) == paths, "Group dependencies changed")
    for base in (ready, quality):
        require(not target.resolve().is_relative_to(base.resolve()), "Keep output outside source trees")
    with create(target) as stage:
        for path in sorted(paths):
            content = selected.get(path)
            if content is None:
                content = file_bytes(ready, path)
                require(sha(content) == doc["files"][path]["sha256"], "Source changed " + path)
            out = stage / path
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("xb") as f:
                f.write(content)
            require(out.read_bytes() == content, "Copy mismatch " + path)
        require(collect(config["placement"], doc, stage) == paths, "Broken relative binding")
    return config["placement"], len(paths), len(selected)


def selection(doc, book):
    overlays = changes(book, doc)
    result = {}
    for key, item in book["groups"].items():
        if not any(t["edits"] for t in item["layers"].values()):
            continue
        check_paths(item["required"])
        for path in item["required"]:
            name = key + "/" + safe(path)
            row = doc["files"][path]
            if name in overlays:
                row = overlays[name]
                result[name] = (row["size"], row["after"])
            else:
                result[name] = (row["size"], row["sha256"])
    check_paths(result)
    require(set(overlays) <= set(result), "Orphan assembly body")
    return result


def ready_zip(doc, book, overlay, ready):
    from zipfile import ZipInfo

    resolved = selection(doc, book)
    changeset = read_changes(overlay, changes(book, doc))
    output = BytesIO()
    with ZipFile(output, "w") as z:
        for name, (size, h) in sorted(resolved.items()):
            key, path = name.split("/", 1)
            raw = changeset.get(name)
            if raw is None:
                raw = file_bytes(ready, path)
            require(len(raw) == size and sha(raw) == h, "Input changed " + name)
            member = ZipInfo(name, (2026, 12, 26, 0, 0, 0))
            member.create_system = 3
            member.external_attr = 0o100644 << 16
            z.writestr(
                member,
                raw,
                compress_type=ZIP_STORED if path.endswith(".png") else ZIP_DEFLATED,
                compresslevel=6,
            )
    data = output.getvalue()
    check_ready(doc, book, data)
    return data


def check_ready(doc, book, data):
    expected = {k: dict(size=size, after=h) for k, (size, h) in selection(doc, book).items()}
    read_changes(data, expected)
    return len(expected)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("quality", type=Path)
    cli.add_argument("ready", type=Path)
    cli.add_argument("key")
    cli.add_argument("target", type=Path)
    placement, total, changed = prepare(**vars(cli.parse_args()))
    print("Separate files", total, "placement-only bodies", changed)
    print("Use the entire group. Quarter turns about +Y, then X/Y/Z shift in metres.")
    for name, rec in placement.items():
        print(name, rec["yaw"], *rec["shift"])
