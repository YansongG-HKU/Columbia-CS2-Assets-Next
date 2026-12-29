"""Assemble the offline multi-repository review from a positive list of verified files."""

import argparse
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from delivery import metadata, checksum, portable
from orbit_integrity import attach
from pack import check_name, check_paths, parse, require, sha
from replay import verify

PROJECTS = {
    "Next": "Columbia-CS2-Assets-Next",
    "Columbia": "Columbia-CS2-Assets",
    "Penn": "Penn-CS2-Assets",
    "Skybridge": "CS2-Skybridge-Assets",
    "Chicago": "UChicago-Campus-CS2-Assets",
}
TABLES = (
    "models lod-costs checks texture-bindings contours windows window-crossings window-sightlines ground surfaces missing finishes perspectives precision normals point-averaging editor-trials placements placement-studies "
    "assembly-residuals assembly-joins lots lot-edges light-anchors site-props site-surfaces"
).split()
REPORTS = "assessment build output_sha256 blender-readback exposure alpha-coverage".split()
VIEWER = "pages.json validation.json runtime.json orbit.js orbit.css THREE-LICENSE.txt".split()
MANIFEST = "review-index.json"
SELECTOR = ("asset_subset.py", "pack.py", "replay.py", "texture_bindings.py")


def read_page(raw):
    token = '<script id="data" type="application/json">'
    page = raw.decode("utf-8")
    require(page.count(token) == 1, "Model dataset missing or duplicated")
    dataset = parse(page.split(token)[1].split("</script>")[0])
    require(
        set(dataset["projects"]) == set(PROJECTS) == set(dataset["counts"])
        and dataset["hasSites"]
        and dataset["hasFinishes"],
        "This package needs the five complete reports",
    )
    return dataset


def local(root, name):
    """Do not follow an unlisted directory junction, symbolic link or a cloud placeholder."""
    parts = check_name(name).split("/")
    path = root
    for part in parts:
        path = path / part
        require(
            not path.is_symlink() and not getattr(path.stat(), "st_file_attributes", 0) & 0x400,
            "Linked entry " + name,
        )
    require(path.is_file() and path.resolve().is_relative_to(root.resolve()), "Missing report file " + name)
    return path


def digest_table(rows):
    check_paths(rows)
    for name, row in rows.items():
        require(
            isinstance(row, list)
            and len(row) == 2
            and type(row[0]) is int
            and 0 < row[0] <= 256 * 1024**2
            and isinstance(row[1], str)
            and len(row[1]) == 64
            and all(c in "0123456789abcdef" for c in row[1]),
            "Invalid file record " + name,
        )


def contents(home, repos):
    """Collect named evidence only, never export recovery directories or entire worktrees."""
    todo = {}

    def add(name, expected=None, source=None):
        check_name(name)
        require(name not in todo and name != MANIFEST, "Duplicate report entry " + name)
        todo[name] = (source if source is not None else local(home, name), expected)

    def text(name):
        data = portable(local(home, name))
        add(name, source=data)
        return data

    def webps(root, images, keys):
        require(
            set(images)
            == {
                key + "-" + str(level) + side + ".webp" for key in keys for level in range(3) for side in "AB"
            },
            "Incomplete images in " + root,
        )
        for name, h in images.items():
            add(root + "/" + name, h)

    add(
        "README.zh-CN.md",
        source=portable(Path(__file__).with_name("REVIEW.zh-CN.md")).replace(b"\r\n", b"\n"),
    )
    for name in SELECTOR:
        source = local(Path(__file__).resolve().parent, name)
        add("selection/" + name, source=portable(source).replace(b"\r\n", b"\n"))
    data = read_page(text("index.html"))
    models = data["models"]
    require(all("orbit" in row for row in data["groups"].values()), "Missing assembly viewer links")
    require(all("windowCuts" in m and "sightlines" in m for m in models), "Missing window review")
    require(all(("ground" in m) == (m["kind"] == "building") for m in models), "Missing ground review")
    attach(home, list(PROJECTS), models, data["groups"])
    for m in models:
        require(
            len(m["finishes"]) == 3 and m["orbit"] == "spatial/" + m["id"] + ".html", "Review mode missing"
        )
    tables = {}
    for table in TABLES:
        tables[table] = list(
            csv.DictReader(io.StringIO(text(table + ".csv").decode("utf-8-sig"), newline=""))
        )
    require(
        [i["project"] + "/" + i["asset"] for i in tables["models"]] == [m["id"] for m in models],
        "Model table mismatch",
    )
    require(
        len(tables["finishes"]) == 3 * len(models)
        and {r["project"] + "/" + r["body"] for r in tables["finishes"]}
        == {m["id"] + level for m in models for level in ("", "_LOD1", "_LOD2")},
        "Body table mismatch",
    )
    require(
        len(tables["perspectives"]) == len(tables["finishes"])
        and all(
            (p["project"], p["body"], p["output_body_sha256"])
            == (f["project"], f["body"], f["output_body_sha256"])
            and p["pixels_after"] == p["member_pixels_after"] == f["conflict_pixels_after"] == "0"
            for p, f in zip(tables["perspectives"], tables["finishes"], strict=True)
        ),
        "Perspective table mismatch",
    )
    import lod_costs

    columns, *parts = lod_costs.export(models)
    require(
        tables["lod-costs"] == [dict(zip(columns, map(str, r), strict=True)) for r in parts],
        "LOD table drift",
    )
    decoded = {
        tuple(r[k] for k in ("project", "placement", "path", "output_sha256")): int(r["triangles"])
        for r in tables["precision"]
        if not r["placement"]
    }
    from lot_edges import export as edge_rows

    rows = edge_rows(models)
    header = next(rows)
    require(
        tables["lot-edges"] == [dict(zip(header, map(str, r), strict=True)) for r in rows],
        "Lot diagram drift",
    )
    sites = parse(text("site-plans.json"))
    from editor_trials import verify as check_trials

    check_trials(tables["editor-trials"], home, models, data["groups"], sites["models"])
    require(data.get("hasPrecision"), "Numeric precision table not linked")
    pages = parse(text("spatial/pages.json"))
    for name in VIEWER:
        if name != "pages.json":
            add("spatial/" + name, pages["runtime"].get(name))
    for k, entry in pages["models"].items():
        require(entry["path"] == "spatial/" + k + ".html", "Invalid preview path")
        add(entry["path"], entry["sha256"])
    for k, entry in pages["groups"].items():
        require(entry["path"] == "spatial/Groups/" + k + ".html", "Invalid assembly page")
        add(entry["path"], entry["sha256"])
    from contours import HEAD as CONTOUR_HEAD, rows_for

    shapes = {}
    require(
        data.get("hasContours") is True and all("contours" in m for m in models), "Missing contour panels"
    )
    from precision_table import precision_entries, verify_table

    from texture_bindings import BINDING_COLUMNS, inventory

    expected_maps = []
    precision = {}
    baselines = {}
    files = {}
    revisions = {}
    for project, repo in PROJECTS.items():
        q = repos / repo / "quality/20261226"
        doc, notes = metadata(q)
        require(doc["project"] == project, "Wrong Git checkpoint")
        revisions[project] = doc["revision"]
        for name, raw in notes.items():
            add("records/" + project + "/" + name, source=raw)
        logs = {key: parse(text(project + "/" + key + ".json")) for key in REPORTS}
        outlines = parse(text("contours/" + project + "/summary.json"))
        for row in rows_for(
            outlines, project, todo[project + "/build.json"][0], todo[project + "/assessment.json"][0], models
        ):
            add(row[-2], row[-1])
            shapes[row[-2]] = dict(zip(CONTOUR_HEAD, map(str, row), strict=True))
        build = logs["build"]
        baselines[project] = logs["blender-readback"]
        require(baselines[project]["revision"] == doc["revision"], "Stale import revision")
        require(
            build["revision"] == doc["revision"]
            and doc["editor"] == "untested"
            and doc["release"] == "not approved",
            "Wrong source or review status",
        )
        if project in sites["builds"]:
            require(sites["builds"][project] == sha(todo[project + "/build.json"][0]), "Outdated site plan")
        families = build["families"]
        require(
            set(families) == {m["asset"] for m in models if m["p"] == project} == set(logs["assessment"]),
            "Inconsistent list of models",
        )
        dest = "Ready/" + project + "/"
        require(
            len(families) == data["counts"][project]["assets"]
            and verify(doc, home / "Ready" / project) == data["counts"][project]["files"],
            "Unexpected project size",
        )
        entries = {name: item["sha256"] for name, item in doc["files"].items()}
        require(entries == logs["output_sha256"], "Git and project differ")
        for model in models:
            if model["p"] != project:
                continue
            family = families[model["asset"]]
            require(model["lodParts"] == lod_costs.breakdown(family), "LOD part counts changed")
            lod_costs.by_member(family, project, decoded)
            cfg = parse((home / dest / check_name(family["directory"]) / "settings.json").read_bytes())
            links, outside = inventory(project, family, cfg, entries)
            require(
                model["outsideMaps"] == outside and model["maps"] == len({r[5] for r in links}),
                "Incorrect cross-folder texture list",
            )
            expected_maps.extend(links)
        for name, h in entries.items():
            add(dest + name, h)
            files[project, name] = h
        if project == "Chicago":
            from assembly_option import ZIP, READY_ZIP, ready_zip, check_ready

            study = parse(notes["QA/assembly-joins.json"])
            variants = ready_zip(doc, study, notes["QA/" + ZIP], home / "Ready" / project)
            require(
                check_ready(doc, study, variants)
                == parse(notes["QA/validation.json"])["joints"]["ready_files"],
                "Missing isolated assembly members",
            )
            add("records/Chicago/QA/" + READY_ZIP, source=variants)
        precision.update(precision_entries(doc, study if project == "Chicago" else None))
        actual_edges = [r for r in tables["lot-edges"] if r["project"] == project]
        if actual_edges or "QA/lot-edges.csv" in notes:
            require(
                "QA/lot-edges.csv" in notes
                and actual_edges
                == list(
                    csv.DictReader(io.StringIO(notes["QA/lot-edges.csv"].decode("utf-8-sig"), newline=""))
                ),
                "Mismatched lot spans",
            )
        if "QA/normals.csv" in notes:
            actual = [r for r in tables["normals"] if r["project"] == project]
            expected = list(
                csv.DictReader(io.StringIO(notes["QA/normals.csv"].decode("utf-8-sig"), newline=""))
            )
            require(actual == expected, "Inconsistent normal table")
        if "QA/precision.csv" in notes:
            actual = [r for r in tables["precision"] if r["project"] == project]
            expected = list(
                csv.DictReader(io.StringIO(notes["QA/precision.csv"].decode("utf-8-sig"), newline=""))
            )
            require(actual == expected, "Inconsistent precision tables")
        for stage in ("originals", "previews"):
            folder = stage + "/" + project
            webps(folder, parse(text(folder + "/images.json")), families)
        if project in ("Chicago", "Skybridge"):
            group = parse(text(project + "/assemblies.json"))
            text(project + "/assembly-joins.json")
            if project == "Chicago":
                joint_baseline = parse(text(project + "/joint-readback.json"))
                require(
                    joint_baseline["study"] == sha(todo[project + "/assembly-joins.json"][0]),
                    "Stale assembly import",
                )
                text(project + "/joint-points.json")
                require(
                    notes["QA/assembly-joins.csv"] == todo["assembly-joins.csv"][0], "Different group summary"
                )
            require(group["build_sha256"] == sha(todo[project + "/build.json"][0]), "Outdated assemblies")
            for key, record in group["groups"].items():
                webps("assemblies", record["images"], ["Group-" + key])
        if project == "Next":
            add(project + "/placement/actual-ground-and-lamp-placement-plan.json")
        if project == "Skybridge":
            for name in (
                "bridge-paths.json",
                "bridge-paths.csv",
                "assembly-placement.json",
                "assembly-audit.json",
                "attachments.csv",
                "LOD-ledger.tsv",
            ):
                add(project + "/" + name)
    require(
        len(tables["texture-bindings"]) == len(expected_maps) == 15 * len(models)
        and {(r[0], r[5]) for r in expected_maps} == {k for k in files if k[1].endswith(".png")}
        and all(list(r) == BINDING_COLUMNS for r in tables["texture-bindings"])
        and sorted(list(r.values()) for r in tables["texture-bindings"]) == sorted(expected_maps),
        "Texture dependencies changed",
    )
    require(not decoded, "Unaccounted FBX costs")
    verify_table(tables["precision"], precision)
    from normal_table import verify_table as verify_normals, compare_counts

    verify_normals(tables["normals"], precision)
    compare_counts(tables["normals"], tables["precision"])
    from point_review import table as point_table

    reports = {p: parse(text("point-normals/" + p + ".json")) for p in PROJECTS}
    head, *measured = point_table(reports, tables["normals"], baselines, joint_baseline)
    require(
        tables["point-averaging"] == [dict(zip(head, map(str, r), strict=True)) for r in measured],
        "Point-normal table drift",
    )
    sensitivity = {}
    for p, group, path, *detail in measured:
        if not group:
            key = (p, path.rsplit("/", 1)[0])
            sensitivity[key] = sensitivity.get(key, 0) + detail[-1]
    require(
        sensitivity == {(m["p"], m["dir"]): m["averagedFaces"] for m in models}, "Point-normal card drift"
    )
    require(
        len(tables["checks"]) == len(files)
        and {(r["project"], r["path"]): r["output_sha256"] for r in tables["checks"]} == files,
        "Output table differs from download",
    )
    require(
        len(shapes) == len(models) * 4 == len(tables["contours"])
        and {r["image"]: r for r in tables["contours"]} == shapes,
        "Contour table mismatch",
    )
    check_paths(todo)
    return todo, revisions


def page_bytes(path):
    """Check literal HTML and the decoded PNG/GLB bytes. Base64 itself may spell a path by chance."""
    from base64 import b64decode, b64encode
    import re
    import zlib
    from delivery import MACHINE

    raw = path.read_bytes()
    manifest = b'<script type="application/json" id="manifest">'
    prefix = b'<script type="application/octet-stream" id="chunk-'
    stop = b"</script>"
    require(raw.count(manifest) == 1, "Unexpected page metadata")
    frames = parse(raw.partition(manifest)[2].partition(stop)[0])["frames"]
    blocks = {}

    def put(key, item):
        require(blocks.setdefault(key, item) == item, "Conflicting preview block " + key)

    for key, frame in frames.items():
        for chunk in frame.get("sources", {"single": frame}).values():
            digest = chunk["texture"]
            put(digest, (digest, 0))
            size = chunk["bytes"]
            require(type(size) is int and 0 < size <= 128 * 1024**2, "Invalid preview geometry length")
            put(chunk.get("block", key), (chunk["glb"], size))

    cursor = 0
    while (start := raw.find(prefix, cursor)) >= 0:
        stop_id = raw.index(b'">', start + len(prefix))
        key = raw[start + len(prefix) : stop_id].decode("ascii")
        require(
            key in blocks and re.fullmatch(r"(?:[ab][012]|[0-9a-f]{64})", key),
            "Unlisted or repeated preview block",
        )
        require(not MACHINE.search(raw, cursor, stop_id + 2), "Local path in markup " + path.name)
        end = raw.index(stop, stop_id + 2)
        encoded = raw[stop_id + 2 : end]
        payload = b64decode(encoded, validate=True)
        require(b64encode(payload) == encoded, "Unexpected preview encoding")
        digest, size = blocks.pop(key)
        if size:
            # Accept exactly one gzip member of the declared length, without trailing data.
            stream = zlib.decompressobj(16 + zlib.MAX_WBITS)
            data = stream.decompress(payload, size + 1)
            require(
                stream.eof and not stream.unused_data and len(data) == size and data.startswith(b"glTF"),
                "Invalid GLB block",
            )
        else:
            data = payload
            require(data.startswith(b"\x89PNG\r\n\x1a\n"), "Invalid PNG block")
        require(
            sha(data) == digest and not MACHINE.search(data),
            "Wrong or machine-local preview bytes " + path.name,
        )
        cursor = end
    require(
        not blocks and cursor and not MACHINE.search(raw, cursor),
        "Incomplete or machine-local preview " + path.name,
    )
    return raw


def input_bytes(name, source):
    if isinstance(source, bytes):
        return source
    if name.startswith("spatial/") and name.endswith(".html"):
        return page_bytes(source)
    return portable(source)


def write_entry(out, name, buf):
    info = ZipInfo(name, (2026, 12, 26, 0, 0, 0))
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    method = ZIP_STORED if name.endswith((".png", ".webp", ".zip")) else ZIP_DEFLATED
    out.writestr(info, buf, compress_type=method, compresslevel=6)


def seal(path, todo, revisions):
    check_paths([MANIFEST, *todo])
    rows = {}
    with ZipFile(path, "x") as out:
        for name, (source, pin) in sorted(todo.items()):
            raw = input_bytes(name, source)
            h = sha(raw)
            require(pin is None or pin == h, "Changed file " + name)
            write_entry(out, name, raw)
            rows[name] = [len(raw), h]
            if len(rows) % 250 == 0:
                print("Archived", len(rows), len(todo), flush=True)
        digest_table(rows)
        doc = dict(
            format="cs2-review-1", editor="untested", release="not approved", revisions=revisions, files=rows
        )
        write_entry(out, MANIFEST, (json.dumps(doc, sort_keys=True, indent=2) + "\n").encode("ascii"))
    return rows


def readback(archive, expected=None):
    with ZipFile(archive) as z:
        check_paths(z.namelist())
        require(MANIFEST in z.namelist() and z.getinfo(MANIFEST).file_size <= 4 * 1024**2, "Missing manifest")
        doc = parse(z.read(MANIFEST))
        require(
            doc["format"] == "cs2-review-1"
            and doc["editor"] == "untested"
            and doc["release"] == "not approved"
            and set(doc["revisions"]) == set(PROJECTS),
            "Review status or scope changed",
        )
        rows = doc["files"]
        digest_table(rows)
        require(
            MANIFEST not in rows
            and set(z.namelist()) == set(rows) | {MANIFEST}
            and (expected is None or expected == rows),
            "Unlisted, missing or stale contents",
        )
        for entry in z.infolist():
            require(entry.external_attr >> 16 == 0o100644, "Non-file entry")
        for name, (size, h) in rows.items():
            require(z.getinfo(name).file_size == size and sha(z.read(name)) == h, "Bad download " + name)
        return len(rows)


def build(home, repos, archive):
    require(not archive.exists() and not archive.is_symlink(), "Choose an unused output filename")
    for root in (home, *(repos / v for v in PROJECTS.values())):
        require(not archive.resolve().is_relative_to(root.resolve()), "Keep the ZIP outside the inputs")
    todo, revisions = contents(home, repos)
    print("Selected", len(todo), "files", flush=True)
    archive.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=archive.parent, prefix=".review-") as tmp:
        staged = Path(tmp) / "output.zip"
        rows = seal(staged, todo, revisions)
        count = readback(staged, rows)
        archive.hardlink_to(staged)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    job = commands.add_parser("build")
    job.add_argument("home", type=Path)
    job.add_argument("repos", type=Path)
    job.add_argument("archive", type=Path)
    job = commands.add_parser("verify")
    job.add_argument("archive", type=Path)
    job.add_argument("sha256")
    args = parser.parse_args()
    if args.mode == "build":
        count = build(args.home, args.repos, args.archive)
        digest = checksum(args.archive)
    else:
        digest = checksum(args.archive)
        require(digest == args.sha256, "Expected a different download")
        count = readback(args.archive)
    print(digest, args.archive.name, count, "files plus index. Editor untested.")
