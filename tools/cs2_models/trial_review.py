"""Prepare or reconcile a private Editor worksheet against a pinned release. No game or publication access."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
import hashlib
from io import StringIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from delivery import checksum
from editor_trials import HEAD, EVIDENCE, TESTS, UNTESTED
from pack import check_name, check_paths, require, sha
from replay import create, digest
from review_bundle import local

NAME = "editor-trials.csv"
IDENTITY = HEAD[: HEAD.index(TESTS[0])]
OUTCOMES = {UNTESTED, "PASS", "FAIL", "BLOCKED"}


def sheet(raw):
    reader = csv.reader(StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    require(next(reader, None) == HEAD, "Use the original Editor columns")
    result = {}
    for n, row in enumerate(reader, 2):
        require(
            len(row) == len(HEAD) and row[0] and row[0] not in result, f"Bad or duplicated trial on line {n}"
        )
        result[row[0]] = dict(zip(HEAD, row, strict=True))
    require(result, "Empty Editor table")
    return result


def template(archive, expected):
    """Pin the stream first, then check each unique context, project index and trial location."""
    with archive.open("rb") as stream:
        require(
            hashlib.file_digest(stream, "sha256").hexdigest() == digest(expected.lower()),
            "ZIP SHA-256 mismatch",
        )
        stream.seek(0)
        with ZipFile(stream) as z:
            check_paths(z.namelist())
            raw = z.read(NAME)
            rows = sheet(raw)
            names = set(z.namelist())
            anchors = {}
            for key, row in rows.items():
                require(
                    key == "/".join(row[f] for f in ("project", "variant", "asset"))
                    and all(row[f] == UNTESTED for f in [*TESTS, "status"])
                    and not any(row[f] for f in EVIDENCE),
                    "Invalid blank trial " + key,
                )
                for name, pin in (
                    (row["project"] + "/output_sha256.json", row["output_index_sha256"]),
                    (row["context_file"], row["context_sha256"]),
                ):
                    require(anchors.setdefault(name, pin) == pin, "Conflicting file references " + key)
                loc = row["location"]
                if row["variant"] == "single":
                    require(
                        loc.startswith("Ready/" + row["project"] + "/")
                        and loc + "/settings.json" in names
                        and loc + "/" + row["asset"] + ".fbx" in names,
                        "Missing model folder " + key,
                    )
                else:
                    require(loc in names, "Missing context " + key)
            for name, h in anchors.items():
                require(sha(z.read(name)) == h, "Wrong trial context " + name)
            return raw


def prepare(raw, dest):
    with create(dest) as work:
        target = work / NAME
        target.write_bytes(raw)
        require(target.read_bytes() == raw, "Template copy failed")


# The nominal date of this export, not the time of an in-game test.
BATCH_START = datetime(2026, 12, 26, tzinfo=timezone.utc)
PLACEHOLDERS = {"", "-", "?", "tbd", "todo", "not_run", "n/a", "none", "unknown", "待填", "未测"}


def outcome(cell):
    for prefix in ("N/A ", "BLOCKED ", "FAIL "):
        if cell.startswith(prefix):
            require(
                cell[len(prefix) :].strip().casefold() not in PLACEHOLDERS, "Supply an observation or reason"
            )
            return "FAIL" if prefix == "FAIL " else "BLOCKED"
    require(cell in OUTCOMES, "Expected PASS, FAIL, BLOCKED, NOT_RUN or N/A followed by a reason")
    return cell


def screenshot(path):
    """Recognize common signatures. This neither decodes an image nor interprets the scene."""
    with path.open("rb") as stream:
        head = stream.read(32)
    return (
        head.startswith(b"\x89PNG\r\n\x1a\n")
        and head[12:16] == b"IHDR"
        or head.startswith(b"\xff\xd8\xff")
        or head.startswith(b"RIFF")
        and head[8:12] == b"WEBP"
    )


def inspect(blank, filled, evidence_root=None):
    original, current = sheet(blank), sheet(filled)
    require(original.keys() == current.keys(), "Missing or extra Editor trials")
    counts, observations = Counter(), Counter()
    files, screenshots, manual = {}, {}, set()
    now = datetime.now(timezone.utc)
    for key, base in original.items():
        row = current[key]
        require(all(row[f] == base[f] for f in IDENTITY), "Changed trial identity or instructions " + key)
        cells = [outcome(row[f]) for f in TESTS]
        observations.update(cells)
        state = next((v for v in ("FAIL", "BLOCKED", UNTESTED) if v in cells), "PASS")
        require(row["status"] == state, "Inconsistent status " + key)
        if set(cells) == {UNTESTED}:
            require(not any(row[f] for f in EVIDENCE), "Untested row carries test details " + key)
            counts[UNTESTED] += 1
            continue
        counts["PARTIAL" if state == UNTESTED else state] += 1
        for f in EVIDENCE:
            if "PASS" in cells or "FAIL" in cells or row[f]:
                require(
                    row[f].strip().casefold() not in PLACEHOLDERS,
                    "Missing or placeholder " + f + " for " + key,
                )
        if any(row[f] == "BLOCKED" for f in TESTS):
            require(row["evidence"], "State the blocking reason or attach an observation " + key)
        if row["utc"]:
            instant = datetime.fromisoformat(row["utc"])
            require(
                instant.utcoffset() == timedelta(0) and "T" in row["utc"] and BATCH_START <= instant <= now,
                "Expected a UTC timestamp within this review period " + key,
            )
        refs = []
        for f in ("evidence", "import_log"):
            if not row[f]:
                continue
            name = check_name(row[f])
            if evidence_root is None:
                continue
            path = local(evidence_root, name)
            if name not in files:
                require(path.stat().st_size > 0, "Empty local evidence " + key)
                files[name] = checksum(path)
            h = files[name]
            refs.append(h)
            if f == "evidence":
                previous = screenshots.setdefault(h, key)
                if previous != key:
                    manual.update([previous, key])
                if not screenshot(path):
                    manual.add(key)
            elif path.suffix.casefold() not in (".log", ".txt", ".json", ".jsonl", ".csv"):
                manual.add(key)
        require(len(refs) < 2 or refs[0] != refs[1], "The observation and import log must be distinct " + key)
    return counts, observations, files, sorted(manual)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("zip", type=Path)
    cli.add_argument("sha256", help="Whole review ZIP digest from the Next PR")
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", type=Path, help="Create a new private directory with an untouched copy")
    action.add_argument("--audit", type=Path, help="Read a working copy of editor-trials.csv")
    cli.add_argument(
        "--evidence-root",
        type=Path,
        help="Also read only evidence and import_log paths relative to this folder",
    )
    args = cli.parse_args()
    if args.prepare and args.evidence_root:
        cli.error("--evidence-root requires --audit")
    try:
        raw = template(args.zip, args.sha256)
        if args.prepare:
            prepare(raw, args.prepare)
            print("Blank trials", len(sheet(raw)), "template SHA-256", sha(raw))
            return
        if args.evidence_root:
            require(args.evidence_root.is_dir(), "Expected an evidence folder")
        counts, cells, files, manual = inspect(raw, args.audit.read_bytes(), args.evidence_root)
        print("Reported rows", dict(counts), "checks", dict(cells), "local evidence files", len(files))
        print(
            "Only record consistency and optional local files were checked. No in-game result or release approval."
        )
        if manual:
            print("Review shared observations or unrecognized screenshot/log formats:", *manual)
        if set(counts) != {"PASS"} or args.evidence_root is None or manual:
            cli.exit(2, "Pending review or local file checks.\n")
    except (BadZipFile, KeyError, ValueError, OSError, csv.Error) as e:
        cli.exit(1, f"Trial check failed: {e}\n")


if __name__ == "__main__":
    main()
