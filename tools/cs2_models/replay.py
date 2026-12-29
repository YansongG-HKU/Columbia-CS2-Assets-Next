"""Check or restore exact staged model files. No game, git or network access.

Only raw zstd dictionaries and stored ZIP entries are used. The member index
and SHA-256s are authoritative. No archive path is ever extracted as a path.
"""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import re
import stat
from tempfile import TemporaryDirectory, TemporaryFile
from zipfile import ZIP_STORED, ZIP_DEFLATED, ZipFile, ZipInfo

from pack import check_name, check_paths, parse, require, sha

PART_SIZE = 16 * 1024**2
# Retain already shared, identical prefixes. New bodies use smaller Git blobs
# so a transport retry never resends the entire compressed archive.
REUSED_PARTS = {"Chicago": 0, "Columbia": 1, "Penn": 4}


def next_size(project, count):
    prefix = REUSED_PARTS.get(project)
    return 4 * 1024**2 if prefix is not None and count >= prefix else PART_SIZE


LIMIT = 256 * 1024**2
FORMAT = "cs2-model-checkpoint-1"


def decode(before, patch, amount, expected):
    import zstandard as zstd

    require(0 < amount < LIMIT, "Unexpected output size")
    header = zstd.frame_content_size(patch)
    require(header in (-1, zstd.CONTENTSIZE_UNKNOWN, amount), "Frame content length mismatch")
    book = zstd.ZstdCompressionDict(before, dict_type=zstd.DICT_TYPE_RAWCONTENT) if before else None
    raw = zstd.ZstdDecompressor(dict_data=book, max_window_size=1024 * 1024).decompress(
        patch, max_output_size=amount, allow_extra_data=False
    )
    require(len(raw) == amount and sha(raw) == expected, "Restored member checksum")
    return raw


def digest(h):
    require(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h), "Invalid SHA-256")
    return h


def safe(p):
    require(re.fullmatch(r"[A-Za-z0-9_./ -]+", check_name(p)), "Unsupported file name " + p)
    require(p.endswith((".fbx", ".png", "/settings.json")), "Unexpected project member " + p)
    return p


def file_bytes(root, path):
    target = root / safe(path)
    require(target.resolve().is_relative_to(root.resolve()) and target.is_file(), path)
    require(0 < target.stat().st_size < LIMIT, path)
    return target.read_bytes()


def validate(doc):
    require(doc["format"] == FORMAT and doc["files"] and doc["parts"], "Invalid or empty checkpoint")
    require(
        doc["project"] in {"Next", "Skybridge", "Columbia", "Penn", "Chicago"}
        and re.fullmatch("[0-9a-f]{40}", doc["revision"]),
        "Unknown project or revision",
    )
    require(
        doc["source_complete"] is (not doc["withheld"])
        and doc["editor"] == "untested"
        and doc["release"] == "not approved",
        "Unexpected checkpoint state",
    )
    check_paths(doc["files"])
    withheld = [safe(f) for v in doc["withheld"].values() for f in v["files"]]
    check_paths(withheld)
    blocked = {name.casefold() for name in withheld}
    for path, row in doc["files"].items():
        safe(path)
        require(path.casefold() not in blocked, "Excluded member " + path)
        digest(row["sha256"])
        require(type(row["size"]) is int and 0 < row["size"] < LIMIT, path)
        if "base" in row:
            name = safe(row["base"])
            require(
                name.startswith(("reference/", "separated/"))
                and name.split("/", 1)[1].casefold() not in blocked,
                name,
            )
            digest(row["base_sha256"])
        if "patch" in row:
            digest(row["patch"])
        else:
            require("base" in row and row["base_sha256"] == row["sha256"], "Unresolved copy")
    require(
        1 <= len(doc["parts"]) <= 128
        and set(doc["parts"]) == {f"changes.zip.part{i:03d}" for i in range(1, len(doc["parts"]) + 1)},
        "Missing or unexpected parts",
    )
    for h in doc["parts"].values():
        digest(h)


def verify(doc, dest):
    validate(doc)
    require(dest.is_dir(), "Missing project root")
    actual = set()
    for f in dest.rglob("*"):
        require(
            not f.is_symlink() and not getattr(f.stat(), "st_file_attributes", 0) & 0x400, "Linked target"
        )
        if f.is_file():
            actual.add(f.relative_to(dest).as_posix())
    require(actual == set(doc["files"]), "Unexpected or missing output files")
    for path, row in doc["files"].items():
        b = file_bytes(dest, path)
        require(len(b) == row["size"] and sha(b) == row["sha256"], "Output drift " + path)
    return len(actual)


def verify_zip(doc, archive):
    """Check a project ZIP directly against a separately supplied Git index."""
    validate(doc)
    prefix = "Ready/" + doc["project"] + "/"
    with ZipFile(archive) as z:
        check_paths(z.namelist())
        actual = set()
        for i in z.infolist():
            name = i.filename
            require(
                0 < i.file_size < LIMIT
                and not i.flag_bits & 1
                and i.compress_type in (ZIP_STORED, ZIP_DEFLATED)
                and not stat.S_ISLNK(i.external_attr >> 16),
                "Unsupported ZIP member " + name,
            )
            if not name.startswith(prefix):
                require(
                    name == "README.zh-CN.md"
                    or (
                        doc["project"] == "Chicago"
                        and name in {"QA/assembly-options.zip", "QA/assembly-ready.zip"}
                    )
                    or (name.startswith("QA/") and name.endswith((".md", ".json", ".csv", ".txt", ".tsv"))),
                    "Unexpected file outside project " + name,
                )
                continue
            path = safe(name[len(prefix) :])
            require(path in doc["files"], "Unexpected file " + path)
            row = doc["files"][path]
            require(i.file_size == row["size"] and sha(z.read(i)) == row["sha256"], "Output drift " + path)
            actual.add(path)
        require(actual == set(doc["files"]), "Missing project members")
        return len(actual)


@contextmanager
def create(dest):
    # Keep an interrupted build out of the final path. All new content is
    # constructed within a private sibling of the never-overwritten target.
    require(not dest.exists() and not dest.is_symlink(), "Target must not exist " + str(dest))
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".cs2-") as tmp:
        work = Path(tmp) / "content"
        work.mkdir()
        yield work
        require(not dest.exists() and not dest.is_symlink(), "Output appeared during build")
        work.rename(dest)


def restore(package, evidence, dest):
    doc = parse((package / "index.json").read_bytes())
    validate(doc)
    for root in (package, evidence):
        require(
            root.is_dir() and not dest.resolve().is_relative_to(root.resolve()), "Separate input and output"
        )
    names = {r["patch"] + ".zst" for r in doc["files"].values() if "patch" in r}
    require({p.name for p in package.glob("changes.zip.part*")} == set(doc["parts"]), "Unexpected split set")
    with TemporaryFile() as parts:
        for name, h in sorted(doc["parts"].items()):
            path = package / name
            require(
                path.resolve().is_relative_to(package.resolve()) and 0 < path.stat().st_size <= PART_SIZE,
                name,
            )
            b = path.read_bytes()
            require(sha(b) == h, "Patch chunk checksum " + name)
            parts.write(b)
        parts.seek(0)
        with ZipFile(parts) as z, create(dest) as work:
            check_paths(z.namelist())
            require(set(z.namelist()) == names, "Inconsistent patch members")
            require(
                all(
                    i.compress_type == ZIP_STORED
                    and i.file_size == i.compress_size
                    and i.file_size < LIMIT
                    and not i.flag_bits & 1
                    for i in z.infolist()
                ),
                "Unexpected encoding",
            )
            for path, row in sorted(doc["files"].items()):
                data = b""
                if "base" in row:
                    data = file_bytes(evidence, row["base"])
                    require(sha(data) == row["base_sha256"], "Source drift " + row["base"])
                if "patch" in row:
                    patch = z.read(row["patch"] + ".zst")
                    require(sha(patch) == row["patch"], "Damaged patch")
                    data = decode(data, patch, row["size"], row["sha256"])
                out = work / path
                out.parent.mkdir(parents=True, exist_ok=True)
                with out.open("xb") as f:
                    f.write(data)
            count = verify(doc, work)
    return count


def encode(old, new):
    import zstandard as zstd

    if old:
        book = zstd.ZstdCompressionDict(old, dict_type=zstd.DICT_TYPE_RAWCONTENT)
        params = zstd.ZstdCompressionParameters.from_level(6, window_log=24, write_checksum=1)
        patch = zstd.ZstdCompressor(dict_data=book, compression_params=params).compress(new)
        if len(patch) + 128 < len(new):
            return patch, True
    return zstd.ZstdCompressor(level=6, write_checksum=True).compress(new), False


def write_package(evidence, source, dest):
    from scope import validate_scope

    data = parse((evidence / "build.json").read_bytes())
    record = validate_scope(evidence, data)
    originals = record["expected"]
    output = parse((evidence / "output_sha256.json").read_bytes())
    check_paths(output)
    require(all(not v["review"] for v in data["families"].values()), "Outstanding review flags")
    # A detached shared atlas can have a different path from its input.
    paths = {}
    for item in data["families"].values():
        folder = item["directory"]
        settings = folder + "/settings.json"
        require(item["settings_sha256"] == output[settings], settings)
        paths[settings] = settings
        for n, mesh in item["meshes"].items():
            name = folder + "/" + n + ".fbx"
            require(mesh["output_sha256"] == output[name] and not mesh["after"]["flags"], name)
            paths[name] = name
        for tex in item["textures"].values():
            p = tex["path"]
            require(tex["output_sha256"] == output[p], p)
            paths[p] = tex.get("input_path", p)
    require(paths.keys() == output.keys(), "Incomplete inventory")
    blocked = {f for v in data["withheld"].values() for f in v["files"]}
    copies = {}

    def location(path):
        folder = record["changes"].get(path, {}).get("folder", "reference")
        require(folder in ("separated", "reference"), path)
        return folder + "/" + safe(path)

    for path, h in sorted(originals.items()):
        if path not in blocked:
            require(sha(file_bytes(evidence, location(path))) == h, "Stale input " + path)
            copies.setdefault(h, path)
    files = {}
    parts = {}
    doc = dict(
        format=FORMAT,
        project=data["project"],
        revision=data["revision"],
        basis=data["basis"],
        source_complete=data["source_complete"],
        withheld=data["withheld"],
        editor=data["editor"],
        release=data["release"],
        parts=parts,
        files=files,
    )
    done = {}
    patches = set()
    with create(dest) as work, TemporaryFile() as stream:
        with ZipFile(stream, "w", compression=ZIP_STORED) as z:
            for path, h in sorted(output.items()):
                if h in done:
                    files[path] = done[h]
                    continue
                current = file_bytes(source, path)
                require(sha(current) == h, path)
                row = dict(size=len(current), sha256=h)
                original = copies.get(h, paths[path])
                old = b""
                if original in originals:
                    require(original not in blocked, "Unreleased dependency")
                    row.update(base=location(original), base_sha256=originals[original])
                    old = file_bytes(evidence, row["base"])
                    require(sha(old) == row["base_sha256"], original)
                if old != current:
                    payload, use_base = encode(old, current)
                    if not use_base:
                        row.pop("base", None)
                        row.pop("base_sha256", None)
                    require(decode(old if use_base else b"", payload, len(current), h) == current, path)
                    patch = sha(payload)
                    if patch not in patches:
                        z.writestr(ZipInfo(patch + ".zst"), payload)
                        patches.add(patch)
                    row.update(patch=patch)
                files[path] = done[h] = row
                if len(done) % 100 == 0:
                    print("Encoded", len(done), flush=True)
        stream.seek(0)
        while chunk := stream.read(next_size(data["project"], len(parts))):
            name = f"changes.zip.part{len(parts) + 1:03d}"
            (work / name).write_bytes(chunk)
            parts[name] = sha(chunk)
        count = verify(doc, source)
        (work / "index.json").write_bytes((json.dumps(doc, sort_keys=True, indent=2) + "\n").encode())
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    cmd = parser.add_subparsers(dest="command", required=True)
    for action, names in (
        ("make", ["evidence", "source", "package"]),
        ("restore", ["package", "evidence", "output"]),
        ("verify", ["package", "output"]),
        ("verify-zip", ["package", "archive"]),
    ):
        sub = cmd.add_parser(action)
        for name in names:
            sub.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.command == "make":
        n = write_package(args.evidence, args.source, args.package)
    elif args.command == "restore":
        n = restore(args.package, args.evidence, args.output)
    elif args.command == "verify-zip":
        n = verify_zip(parse((args.package / "index.json").read_bytes()), args.archive)
    else:
        n = verify(parse((args.package / "index.json").read_bytes()), args.output)
    print(args.command, n, "members checked. Game Editor untested.")
