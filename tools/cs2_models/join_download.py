"""Join numbered GitHub draft downloads and verify the complete ZIP (Python 3.10+)."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory


def check(condition, message):
    if not condition:
        raise ValueError(message)


def valid_hash(value):
    return isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{64}", value))


def index(archive, size=64 * 1024**2):
    """Compute the volume table without modifying the original ZIP."""
    check(archive.is_file() and not archive.is_symlink(), "Expected an ordinary file")
    check(type(size) is int and 0 < size <= 256 * 1024**2, "Invalid volume size")
    parts = []
    digest = hashlib.sha256()
    total = 0
    with archive.open("rb") as src:
        while data := src.read(size):
            digest.update(data)
            total += len(data)
            parts.append({"size": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    obj = {
        "format": "cs2-zip-parts-1",
        "file": archive.name,
        "size": total,
        "sha256": digest.hexdigest(),
        "parts": parts,
    }
    validate(obj)
    return obj


def validate(obj):
    check(obj.get("format") == "cs2-zip-parts-1", "Unknown volume format")
    name = obj.get("file")
    check(isinstance(name, str) and re.fullmatch(r"CS2-[a-zA-Z0-9_-]+\.zip", name), "Invalid ZIP name")
    check(valid_hash(obj.get("sha256")), "Missing complete SHA-256")
    parts = obj.get("parts")
    check(isinstance(parts, list) and 1 <= len(parts) <= 999, "Invalid volume count")
    for i, row in enumerate(parts):
        check(type(row.get("size")) is int and 0 < row["size"] <= 256 * 1024**2, "Invalid volume size")
        check(valid_hash(row.get("sha256")), "Invalid volume digest")
        if i == len(parts) - 1:
            check(row["size"] <= parts[0]["size"], "Oversized last volume")
        else:
            check(row["size"] == parts[0]["size"], "Inconsistent volume sizes")
    check(type(obj.get("size")) is int and sum(p["size"] for p in parts) == obj["size"], "Inconsistent total")


def assemble(table, sha256):
    """Only publish the new file after checking all parts and a separately supplied digest."""
    check(
        table.is_file() and not table.is_symlink() and table.stat().st_size < 256 * 1024,
        "Invalid volume index",
    )
    doc = json.loads(table.read_text(encoding="utf-8-sig"))
    validate(doc)
    name = doc["file"]
    check(table.name == name + ".parts.json", "Index name mismatch")
    check(doc["sha256"] == sha256.lower(), "Check the SHA-256 in the release or review")
    dest = table.with_name(name)
    check(not dest.is_symlink() and not dest.exists(), "Output already exists")
    whole = hashlib.sha256()
    with TemporaryDirectory(dir=table.parent) as folder:
        temp = Path(folder) / "partial.zip"
        with temp.open("xb") as out:
            for i, item in enumerate(doc["parts"], 1):
                path = table.with_name(f"{name}.{i:03d}")
                check(
                    path.is_file() and not path.is_symlink() and path.stat().st_size == item["size"],
                    f"Missing or wrong size: {path.name}",
                )
                digest = hashlib.sha256()
                with path.open("rb") as src:
                    while block := src.read(1024 * 1024):
                        digest.update(block)
                        whole.update(block)
                        out.write(block)
                check(digest.hexdigest() == item["sha256"], f"Damaged volume: {path.name}")
        check(
            whole.hexdigest() == doc["sha256"] and temp.stat().st_size == doc["size"], "Joined file mismatch"
        )
        # Windows rename on the same volume refuses an existing destination, including on exFAT.
        # On POSIX rename could replace a file created while we were checking the volumes.
        if os.name == "nt":
            temp.rename(dest)
        else:
            dest.hardlink_to(temp)
    return dest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("table", type=Path, help="CS2-*.zip.parts.json next to .001, .002, ...")
    cli.add_argument("sha256", help="Full ZIP digest from the draft or pull request")
    args = cli.parse_args()
    print(assemble(args.table, args.sha256))
