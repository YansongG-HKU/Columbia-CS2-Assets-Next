"""Reproduce the original inputs of the intermediate November pitched roof patch."""

import argparse
import sys
from pathlib import Path, PurePosixPath
import struct
import zlib


def optimize_png(raw, record):
    require(sha(raw) == record["before_sha256"], "Different archived input")
    start = 8
    parts = []
    while start < len(raw):
        size = struct.unpack_from(">I", raw, start)[0]
        end = start + size + 12
        block = raw[start:end]
        require(end <= len(raw) and zlib.crc32(block[4:-4]) == struct.unpack(">I", block[-4:])[0], "PNG CRC")
        parts.append((block[4:8], block))
        start = end
    data = zlib.decompress(b"".join(part[8:-4] for k, part in parts if k == b"IDAT"))
    require(sha(data) == record["scanline_sha256"], "IDAT changed")
    payload = zlib.compress(data, 9)
    chunk = b"IDAT" + payload
    stream = struct.pack(">I", len(payload)) + chunk + struct.pack(">I", zlib.crc32(chunk))
    result = [raw[:8]]
    for kind, part in parts:
        if kind != b"IDAT":
            result.append(part)
        elif stream:
            result.append(stream)
            stream = b""
    return b"".join(result)


def recreate_fbx(path):
    from io_scene_fbx import encode_bin, parse_fbx
    import tempfile

    root, version = parse_fbx.parse(str(path))
    require(version == 7400, "Unexpected FBX baseline")
    methods = dict(
        zip(
            "BCZYILFDRSilfdbc",
            "bool char int8 int16 int32 int64 float32 float64 bytes string int32_array int64_array float32_array float64_array bool_array byte_array".split(),
        )
    )

    def encode(node):
        new = encode_bin.FBXElem(node.id)
        for tag, value in zip(node.props_type, node.props):
            if (
                node.id in (b"Filename", b"FileName", b"RelativeFilename")
                and isinstance(value, bytes)
                and value
            ):
                value = PurePosixPath(value.decode("utf8").replace(chr(92), "/")).name.encode("utf8")
            getattr(new, "add_" + methods[chr(tag)])(value)
        new.elems = [encode(child) for child in node.elems]
        return new

    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "source.fbx"
        with encode_bin.FBXElem.enable_multithreading_cm():
            encoded = encode(root)
        encode_bin.write(str(out), encoded, 7500)
        return out.read_bytes()


def run(runtime, repo, store, evidence):
    global require, sha
    sys.path.insert(0, str(runtime.resolve(strict=True)))
    import bpy

    sys.path.append(str(Path(__file__).resolve().parent))
    from pack import Tree, sha, parse, require, lfs_path

    require(sys.flags.isolated and bpy.app.background, "Run in isolated Blender Python")
    prefix = "candidates/20261120-three-campus/"
    stem = "NA_ClaudiaCohenHall_7x5_LOD2"
    directory = evidence / "prior-roof"
    directory.mkdir(exist_ok=True)
    with Tree(repo, "0afdaf33") as tree:
        encoding = parse(tree.read(prefix + "texture-encoding.json"))["files"]
        entries = [
            row
            for row in encoding
            if row["path"].startswith("ClaudiaCohenHall/" + stem)
            and row["before_sha256"] != row["after_sha256"]
        ]
        require(len(entries) == 2, "Unexpected map inputs")

    def persist(blob, h):
        print(h[:9], len(blob), sha(blob), flush=True)
        require(sha(blob) == h, "Prior candidate mismatched")
        p = directory / h
        if not p.exists():
            with p.open("xb") as fp:
                fp.write(blob)
        require(sha(p.read_bytes()) == h, h)

    source = "ac516f69295d3789dfcc67b25a4476c2a294e7882a13d11528cfe961233fc588"
    path = lfs_path(store, source)
    require(sha(path.read_bytes()) == source, "Unexpected LFS file")
    persist(recreate_fbx(path), "934d3efbe4f8add3f71f7f953764c2a6bf67875521b88c488e2b83766d6a3064")
    for row in entries:
        raw = lfs_path(store, row["before_sha256"]).read_bytes()
        persist(optimize_png(raw, row), row["after_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("runtime", "repo", "store", "evidence"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
