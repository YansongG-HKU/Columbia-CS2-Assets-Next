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
    if doc["project"] == "Skybridge":
        rows += ["LOD-ledger.tsv", "assembly-placement.json", "attachments.csv"]
        for name, key in [
            ("LOD-ledger.tsv", "ledger_sha256"),
            ("assembly-placement.json", "placement_sha256"),
        ]:
            require(sha((quality / name).read_bytes()) == check["assemblies"][key], "Bridge assembly drift")
    if doc["project"] == "Chicago":
        rows.append("assembly-residuals.csv")
    credits = quality / "CREDITS.md"
    if doc["project"] == "Columbia" or credits.is_file():
        rows.append("CREDITS.md")
    notes = {"QA/" + name: portable(quality / name).replace(b"\r\n", b"\n") for name in rows}
    notes["QA/index.json"] = portable(quality / "payload/index.json")
    notes["README.zh-CN.md"] = portable(quality / "README.md").replace(b"\r\n", b"\n")
    check_paths(notes)
    return doc, notes


def check_archive(quality, archive):
    doc, notes = metadata(quality)
    count = verify_zip(doc, archive)
    with ZipFile(archive) as z:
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
                method = ZIP_STORED if name.endswith(".png") else ZIP_DEFLATED
                out.writestr(entry, data, compress_type=method, compresslevel=6)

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
