"""Build or verify a single project download against its independent Git checkpoint."""

import argparse
from collections import Counter
from hashlib import file_digest
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from pack import parse, require, sha, check_paths
from replay import validate, verify, verify_zip

MACHINE = re.compile(
    rb"(?i)(?:[A-Z]:[\\/](?:users|home|temp|documents|desktop|CS2|workspace)|file:///|/users/[^/]+/|/home/[^/]+/|@gmail\.com|@outlook\.com|github_pat_|ghp_[A-Za-z0-9]{20}|BEGIN (?:RSA|OPENSSH) PRIVATE)"
)


def portable(file):
    raw = file.read_bytes()
    require(not MACHINE.search(raw), "Machine-local metadata in " + file.name)
    if file.suffix.lower() == ".fbx":
        require(
            not re.search(rb"(?:[A-Za-z]:[\\/]|/home/|/Users/)[A-Za-z0-9_.][ -~]{3,120}(?:\\|/)", raw),
            "Possible embedded absolute path " + file.name,
        )
    return raw


def metadata(quality):
    def load(path):
        return parse(portable(quality / path))

    doc = load("payload/index.json")
    validate(doc)
    check = load("validation.json")
    from window_cull import verify_delivery

    from oculus import verify_delivery as verify_oculus

    verify_delivery(doc, check.get("culled_windows", {}))
    verify_oculus(doc, check.get("chapel_oculus", {}))
    if "equal_depth_hits" in check:
        from backing_evidence import verify_events

        verify_events(check["equal_depth_hits"], doc)
    src = load("source-ledger.json")
    for key in ("revision", "project"):
        require(src[key] == doc[key] == check[key], "Wrong project or revision")
    require(
        src["withheld"] == doc["withheld"] and sorted(doc["withheld"]) == check["withheld"],
        "Omissions changed",
    )
    require(
        check["files"] == dict(Counter(Path(k).suffix for k in doc["files"]))
        and check["checked_fbx"] == check["files"][".fbx"],
        "Readback scope",
    )
    require(
        check["editor"] == doc["editor"] and check["release"] == doc["release"], "Approval status changed"
    )
    require(check["index_sha256"] == sha((quality / "payload/index.json").read_bytes()), "Stale verification")
    rows = [
        "source-ledger.json",
        "validation.json",
        "models.csv",
        "windows.csv",
        "surfaces.csv",
        "finishes.csv",
    ]
    if "lot_edges" in check:
        rows.append("lot-edges.csv")
        require(
            check["lot_edges"]["table_sha256"]
            == sha(portable(quality / "lot-edges.csv").replace(b"\r\n", b"\n")),
            "Different lot edges",
        )
    from normal_table import required as needs_normals

    require(not needs_normals(doc) or "normals" in check, "Missing corner validation")
    if "normals" in check:
        require("precision" in check, "Missing precision study")
        rows.append("normals.csv")
    if "precision" in check:
        rows.append("precision.csv")
    if "perspectives" in check:
        study = check["perspectives"]
        require(
            study["table_sha256"] == sha(portable(quality / "perspectives.csv").replace(b"\r\n", b"\n"))
            and study["standalone_after"] == study["within_member_after"] == 0
            and study["max_delta_m"] <= 0.001,
            "Unverified perspective checks",
        )
        rows.append("perspectives.csv")
    if doc["project"] == "Skybridge":
        rows += ["LOD-ledger.tsv", "assembly-placement.json", "attachments.csv"]
        for name, key in [
            ("LOD-ledger.tsv", "ledger_sha256"),
            ("assembly-placement.json", "placement_sha256"),
        ]:
            require(sha((quality / name).read_bytes()) == check["assemblies"][key], "Bridge assembly drift")
    if doc["project"] == "Chicago":
        rows.extend(
            ["assembly-residuals.csv", "assembly-joins.json", "assembly-joins.csv", "assembly-poses.csv"]
        )
    credits = quality / "CREDITS.md"
    if doc["project"] == "Columbia" or credits.is_file():
        rows.append("CREDITS.md")
    notes = {"QA/" + name: portable(quality / name).replace(b"\r\n", b"\n") for name in rows}
    if doc["project"] == "Chicago":
        from assembly_option import ZIP, changes, read_changes

        proof = check["joints"]
        data = portable(quality / ZIP)
        report = notes["QA/assembly-joins.json"]
        require(
            sha(data) == proof["overlay_sha256"]
            and sha(report) == proof["report_sha256"]
            and sha(notes["QA/assembly-joins.csv"]) == proof["csv_sha256"],
            "Changed assembly package",
        )
        require(sha(notes["QA/assembly-poses.csv"]) == proof["poses_sha256"], "Changed placements")
        expected = changes(parse(report), doc)
        require(len(expected) == proof["bodies"] and proof["conflict_after"] == 0, "Overlay scope mismatch")
        read_changes(data, expected)
        notes["QA/" + ZIP] = data
    if "precision" in check:
        from precision_table import precision_summary

        assembly = parse(notes["QA/assembly-joins.json"]) if doc["project"] == "Chicago" else None
        require(
            precision_summary(notes["QA/precision.csv"], doc, assembly) == check["precision"],
            "Precision table does not match validated files",
        )
        if "normals" in check:
            from normal_table import summary as normal_summary

            require(
                normal_summary(notes["QA/normals.csv"], doc, assembly, notes["QA/precision.csv"])
                == check["normals"],
                "Normal validation mismatch",
            )
    notes["QA/index.json"] = portable(quality / "payload/index.json")
    notes["README.zh-CN.md"] = portable(quality / "README.md").replace(b"\r\n", b"\n")
    check_paths(notes)
    return doc, notes


def check_archive(quality, archive):
    doc, notes = metadata(quality)
    count = verify_zip(doc, archive)
    with ZipFile(archive) as z:
        if doc["project"] == "Chicago":
            from assembly_option import READY_ZIP, check_ready

            name = "QA/" + READY_ZIP
            notes[name] = z.read(name)
            book = parse(notes["QA/assembly-joins.json"])
            count_ready = check_ready(doc, book, notes[name])
            require(
                count_ready == parse(notes["QA/validation.json"])["joints"]["ready_files"],
                "Different option count",
            )
        require(
            {n for n in z.namelist() if not n.startswith("Ready/")} == set(notes),
            "Unexpected or missing documentation",
        )
        for name, raw in notes.items():
            require(
                z.getinfo(name).file_size == len(raw) and z.read(name) == raw, "Different evidence " + name
            )
    return count


def build(quality, archive, ready):
    require(not archive.exists() and not archive.is_symlink(), "Choose an unused archive name")
    for root in (ready, quality):
        require(not archive.resolve().is_relative_to(root.resolve()), "Archive outside source trees required")
    doc, notes = metadata(quality)
    verify(doc, ready)
    archive.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=archive.parent, prefix=".download-") as d:
        staged = Path(d) / "delivery.zip"
        with ZipFile(staged, "w") as out:

            def add(name, data):
                entry = ZipInfo(name, (2026, 12, 26, 0, 0, 0))
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                method = ZIP_STORED if name.endswith((".png", ".zip")) else ZIP_DEFLATED
                out.writestr(entry, data, compress_type=method, compresslevel=6)

            if doc["project"] == "Chicago":
                from assembly_option import ZIP, READY_ZIP, ready_zip

                book = parse(notes["QA/assembly-joins.json"])
                notes["QA/" + READY_ZIP] = ready_zip(doc, book, notes["QA/" + ZIP], ready)
            for name, raw in sorted(notes.items()):
                add(name, raw)
            for name in sorted(doc["files"]):
                add("Ready/" + doc["project"] + "/" + name, portable(ready / name))
        count = check_archive(quality, staged)
        archive.hardlink_to(staged)
    return count


def checksum(archive):
    with archive.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("quality", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--build-from", type=Path, metavar="READY_PROJECT")
    args = parser.parse_args()
    if args.build_from:
        n = build(args.quality, args.archive, args.build_from)
    else:
        n = check_archive(args.quality, args.archive)
    print(checksum(args.archive), args.archive.name, n, "project files, evidence checked. Editor untested.")
