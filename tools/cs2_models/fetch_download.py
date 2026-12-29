"""Resume a verified model or review ZIP from the selected GitHub draft, using gh for GET only."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import time

from join_download import check, valid_hash, validate

RELEASE = "model-qa-20261226-strict"
PACKAGES = {
    "Next": ("Columbia-CS2-Assets-Next", "CS2-Next-20261226-r3.zip"),
    "Columbia": ("Columbia-CS2-Assets", "CS2-Columbia-20261226-r4.zip"),
    "Penn": ("Penn-CS2-Assets", "CS2-Penn-20261226-r4.zip"),
    "Chicago": ("UChicago-Campus-CS2-Assets", "CS2-Chicago-20261226.zip"),
    "Skybridge": ("CS2-Skybridge-Assets", "CS2-Skybridge-20261226-r2.zip"),
    "Dashboard": ("Columbia-CS2-Assets-Next", "CS2-Campus-Review-20261226.zip"),
}
MAX_CHUNK = 64 * 1024**2


def api(path, binary=False):
    accept = "application/octet-stream" if binary else "application/vnd.github+json"
    args = ["gh", "api", "--hostname", "github.com", "--method", "GET", "--header", "Accept: " + accept, path]
    for attempt in range(4):
        try:
            response = subprocess.run(
                args,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=1200 if binary else 120,
                env=dict(os.environ, GH_PROMPT_DISABLED="1"),
            )
            if response.returncode == 0:
                return response.stdout if binary else json.loads(response.stdout)
        except (subprocess.TimeoutExpired, json.JSONDecodeError):
            pass
        if attempt < 3:
            time.sleep(3 * 2**attempt)
    raise RuntimeError("GitHub GET failed. Check gh authentication and connectivity, then rerun.")


def number(asset):
    n = asset["id"]
    check(type(n) is int and n > 0, "Invalid GitHub ID")
    return str(n)


def listing(get, path):
    for i in range(1, 11):
        rows = get(path + "?per_page=100&page=" + str(i))
        check(type(rows) is list and len(rows) <= 100, "Invalid GitHub asset list")
        yield from rows
        if len(rows) < 100:
            return
    raise ValueError("Unexpected number of GitHub pages")


def inventory(repo, filename, expected, get):
    path = "repos/YansongG-HKU/" + repo + "/releases"
    draft = next((d for d in listing(get, path) if d["tag_name"] == RELEASE), None)
    check(draft is not None, "No matching release. Draft access requires repository write permission.")
    assets = {}
    for row in listing(get, path + "/" + number(draft) + "/assets"):
        label = row["name"]
        if label == filename or label.startswith(filename + "."):
            check(label not in assets and row["state"] == "uploaded", "Ambiguous or unfinished release file")
            assets[label] = row

    def fetch(name):
        row = assets[name]
        raw = get(path + "/assets/" + number(row), True)
        check(
            len(raw) == row["size"] and row["digest"] == "sha256:" + hashlib.sha256(raw).hexdigest(),
            "Release asset checksum mismatch: " + name,
        )
        return raw

    table = filename + ".parts.json"
    if table in assets:
        check(filename not in assets and 0 < assets[table]["size"] <= 256 * 1024, "Unexpected volume index")
        desc = json.loads(fetch(table))
        validate(desc)
        check(
            desc["file"] == filename and desc["sha256"] == expected, "Check the whole ZIP SHA-256 in the PR"
        )
        rows = desc["parts"]
        names = [f"{filename}.{i:03}" for i in range(1, len(rows) + 1)]
        check(set(assets) == {table, *names}, "Incomplete or unexpected volume set")
    else:
        check(set(assets) == {filename}, "Expected a single ZIP or numbered parts")
        names = [filename]
        rows = [dict(size=assets[filename]["size"], sha256=expected)]
    for name, part in zip(names, rows, strict=True):
        remote = assets[name]
        check(
            type(part["size"]) is int
            and 0 < part["size"] <= MAX_CHUNK
            and remote["size"] == part["size"]
            and remote["digest"] == "sha256:" + part["sha256"],
            "Invalid release metadata for " + name,
        )
    check(sum(r["size"] for r in rows) <= 4 * 1024**3, "Unexpected archive size")
    return list(zip(names, rows, strict=True)), fetch


def regular(path):
    info = path.lstat()
    check(
        stat.S_ISREG(info.st_mode)
        and not getattr(info, "st_file_attributes", 0) & 0x400
        and info.st_nlink == 1,
        "Expected an ordinary unlinked download file",
    )
    return info


def lock(stream):
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def receive(project, expected, folder, get=api):
    """Append only after rechecking each complete prefix. Never overwrite a destination."""
    repo, name = PACKAGES[project]
    expected = expected.lower()
    check(valid_hash(expected) and folder.is_dir(), "Supply the ZIP SHA-256 and an existing output folder")
    folder = folder.resolve(strict=True)
    dest = folder / name
    if dest.exists() or dest.is_symlink():
        check(dest.is_file() and not dest.is_symlink(), "Unexpected destination")
        with dest.open("rb") as f:
            check(
                hashlib.file_digest(f, "sha256").hexdigest() == expected,
                "A different destination already exists",
            )
        return dest
    chunks, fetch = inventory(repo, name, expected, get)
    tmp = dest.with_name(name + "." + expected + ".partial")
    mode = "r+b" if tmp.exists() or tmp.is_symlink() else "x+b"
    if mode == "r+b":
        regular(tmp)
    with tmp.open(mode) as f:
        lock(f)
        existing = regular(tmp)
        check(os.path.samestat(existing, os.fstat(f.fileno())), "Checkpoint changed")
        size = sum(r["size"] for _, r in chunks)
        check(
            existing.st_size <= size and shutil.disk_usage(folder).free >= size - existing.st_size,
            "Unexpected checkpoint length or insufficient free space",
        )
        for i, (part, row) in enumerate(chunks, 1):
            n = row["size"]
            saved = f.read(n)
            if len(saved) < n:
                data = fetch(part)
                check(data.startswith(saved), "Incomplete prefix has changed: " + part)
                check(
                    len(data) == n and hashlib.sha256(data).hexdigest() == row["sha256"],
                    "Bad volume: " + part,
                )
                f.seek(0, os.SEEK_END)
                f.write(data[len(saved) :])
                f.flush()
                os.fsync(f.fileno())
                print(f"{i}/{len(chunks)} verified {part}", flush=True)
            else:
                check(hashlib.sha256(saved).hexdigest() == row["sha256"], "Corrupt checkpoint: " + part)
        check(f.tell() == size and not f.read(1), "Unexpected final length")
        f.seek(0)
        check(hashlib.file_digest(f, "sha256").hexdigest() == expected, "Whole ZIP digest mismatch")
    check(os.path.samestat(regular(tmp), existing), "Checkpoint changed")
    if os.name == "nt":
        tmp.rename(dest)
    else:
        dest.hardlink_to(tmp)
        tmp.unlink()
    return dest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", choices=PACKAGES)
    cli.add_argument("sha256", help="Full ZIP SHA-256 copied from the corresponding pull request")
    cli.add_argument(
        "--output", type=Path, default=Path.cwd(), help="Existing local folder (default current)"
    )
    options = cli.parse_args()
    result = receive(options.project, options.sha256, options.output)
    print("SHA-256 verified", options.sha256.lower(), result)
