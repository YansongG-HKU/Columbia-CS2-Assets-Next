"""Read-only independent validation for the three-campus secondary model candidates."""

import struct
import zlib
from io import BytesIO
import numpy as np
from PIL import Image
import zstandard as zstd
from static_fbx import parse_fbx
from pack import require, sha, check_name, parse, ziprows
from replay import decode
from static_fbx import prop, encode_fbx, ARRAY
from functools import lru_cache
import json

LIMIT = 192 * 1024**2
HEADER = b"\x89PNG\r\n\x1a\n"
IRV = (
    (930, 809, 3680, 1888),
    (1232, 1134, 3680, 2016),
    (1537, 1465, 3680, 2144),
    (1799, 1003, 3680, 2272),
    (3214, 3697, 3680, 2400),
    (3216, 3866, 3744, 2080),
)
FAR = ((1332, 1307, 608, 1184), (1408, 1390, 1184, 1888), (1473, 1274, 1184, 1696))
STEIN = (
    (1344, 1039, 3424, 2912),
    (2822, 3550, 3424, 3040),
    (3029, 1767, 3424, 3168),
    (3875, 3890, 736, 672),
    (3875, 3909, 608, 672),
    (3875, 3928, 480, 672),
    (3875, 3948, 864, 672),
)


def png_stream(b):
    require(b.startswith(HEADER), "Missing PNG header")
    spans = []
    cursor = 8
    while cursor < len(b):
        length = struct.unpack_from(">I", b, cursor)[0]
        tag = cursor + 4
        end = tag + length + 4
        crc = struct.unpack_from(">I", b, end)[0]
        require(zlib.crc32(b[tag:end]) == crc, "PNG checksum")
        chunk = b[tag : tag + 4]
        if chunk == b"IDAT":
            require(not spans or spans[-1][1] == cursor, "Non-adjacent IDAT chunks")
            spans.append((cursor, end + 4))
        cursor = end + 4
    require(spans and cursor == len(b) and chunk == b"IEND", "Incomplete PNG")
    z = zlib.decompressobj()
    rows = z.decompress(b"".join(b[x + 8 : y - 4] for x, y in spans), LIMIT)
    require(z.eof and not z.unused_data and not z.unconsumed_tail, "Extra PNG data")
    return b[: spans[0][0]], rows, b[spans[-1][1] :]


def write_stream(prefix, data, tail):
    raw = zlib.compress(data, 8)
    payload = b"IDAT" + raw
    return prefix + struct.pack(">I", len(raw)) + payload + struct.pack(">I", zlib.crc32(payload)) + tail


def atlas(file, b):
    """Apply only the registered constant samples, retaining the original PNG filters."""
    if file.startswith("NA_IrvineAuditorium_"):
        plan = FAR if "_LOD2_" in file else IRV
    else:
        require(file.startswith("NA_SteinbergDietrich_") and "_LOD2_" not in file, file)
        plan = STEIN
    prefix, rows, tail = png_stream(b)
    with Image.open(BytesIO(b)) as im:
        w, h = im.size
        require(w == h and w in (1024, 2048, 4096) and im.mode in ("RGBA", "RGB"), "Atlas mode")
        size = len(im.getbands())
        a = np.array(im)
    stripe = 1 + w * size
    require(len(rows) == stripe * h, "Unexpected PNG filters")
    buf = np.frombuffer(rows, dtype="u1").copy().reshape(h, stripe)
    for sx, sy, x, y in plan:
        a[y - 32 : y + 32, x - 32 : x + 32] = a[sy, sx]
    # Recompute predictors only for the affected pixels and their right and lower neighbours.
    for _, _, x, y in plan:
        left = x - 32
        top = y - 32
        for iy in range(top, top + 65):
            mode = int(buf[iy, 0])
            require(mode in range(5), "PNG predictor")
            tile = a[iy - 1 : iy + 1, left - 1 : left + 65].astype(np.int16)
            old, r, u = tile[0, :-1], tile[1, :-1], tile[0, 1:]
            if mode == 4:
                err = np.abs(np.stack((u - old, r - old, r + u - 2 * old)))
                pred = np.choose(err.argmin(axis=0), (r, u, old))
            else:
                pred = (0, r, u, (r + u) // 2)[mode]
            out = tile[1, 1:] - pred
            buf[iy, 1 + left * size : 1 + (left + 65) * size] = out.ravel().astype("u1")
    return write_stream(prefix, buf.tobytes(), tail)


def unpack(data, base=b""):
    size = zstd.frame_content_size(data)
    require(0 < size < LIMIT, "Invalid compressed frame size")
    d = zstd.ZstdCompressionDict(base, dict_type=zstd.DICT_TYPE_RAWCONTENT) if base else None
    raw = zstd.ZstdDecompressor(dict_data=d, max_window_size=262144).decompress(
        data, max_output_size=size, allow_extra_data=False
    )
    require(len(raw) == size, "Frame length mismatch")
    return raw


def xor_bytes(delta, old):
    n = min(len(old), len(delta))
    array = np.frombuffer(delta, "u1").copy()
    array[:n] ^= np.frombuffer(old, "u1", count=n)
    return array.tobytes()


def encoded_arrays(old):
    if not old:
        return
    for node in parse_fbx(old)[0].walk():
        for field in node.raw:
            if field[:1] in b"ifdlbc" and struct.unpack_from("<I", field, 5)[0]:
                require(len(node.raw) == 1, "Compound FBX array")
                yield node.array().tobytes()


def decode_alt(old, raw):
    mode = raw[:1]
    if mode == b"R":
        return raw[1:]
    if mode in (b"I", b"P"):
        prefix, rows, tail = png_stream(old)
        require(len(raw) == 1 + len(rows), "Unexpected scanline count")
        return write_stream(prefix, raw[1:] if mode == b"I" else xor_bytes(raw[1:], rows), tail)
    require(mode in (b"F", b"D"), "Unknown patch representation")
    count = struct.unpack_from("<I", raw, 1)[0]
    require(count < 50000, "Oversized array table")
    cursor = 5
    result = BytesIO()
    inputs = encoded_arrays(old)
    total = 0
    for _ in range(count):
        n, size = struct.unpack_from("<II", raw, cursor)
        cursor += 8
        total += n + size
        if mode == b"D":
            length = struct.unpack_from("<I", raw, cursor)[0]
            cursor += 4
        else:
            length = size
        require(cursor + n + length <= len(raw) and total < LIMIT, "Array span")
        result.write(raw[cursor : cursor + n])
        cursor += n
        old_values = next(inputs, b"")
        delta = raw[cursor : cursor + length]
        cursor += length
        values = unpack(delta, old_values) if mode == b"D" else xor_bytes(delta, old_values)
        require(len(values) == size, "Incorrect array length")
        result.write(zlib.compress(values, 9))
    require(result.tell() + len(raw) - cursor < LIMIT, "Output exceeds limit")
    result.write(raw[cursor:])
    return result.getvalue()


PORTABLE = "candidates/three-campus-portable/patches/"


def portable_index(tree, p):
    index = parse(tree.read(PORTABLE + "index.json"))
    key = p + "/"
    rows = {k: r for k, r in index.items() if k.startswith(key)}
    payloads = {}
    for name, data in ziprows(tree.read(PORTABLE + p + ".zip")):
        require(name.endswith(".zst") and key + name[:-4] not in payloads, "Unexpected portable content")
        payloads[key + name[:-4]] = data
    require(
        set(payloads)
        == {k + "/" + n for k, r in rows.items() for n, x in r["patch"].items() if not x.get("atlas")},
        "Portable patch coverage",
    )
    return rows, payloads


def input_list(folder):
    from collections import defaultdict

    record = parse((folder / "inputs.json").read_bytes())
    by_sha = {}
    by_name = defaultdict(list)
    for path, h in record["expected"].items():
        if path in record["pending"]:
            continue
        d = record["changes"].get(path, {}).get("folder", "reference")
        require(d in ("separated", "reference"), "Unexpected portable source")
        f = folder / d / check_name(path)
        by_sha[h] = f
        by_name[f.name].append((h, f))
    return by_sha, by_name


def readfile(f, h):
    v = f.read_bytes()
    require(sha(v) == h, f.name)
    return v


def originals(row):
    return {n: row["patch"].get(n, {}).get("before", h) for n, h in row["final"].items()}


def localize(blob, row, mode=None):
    obj, version = parse_fbx(blob)
    hashes = originals(row)
    for node in obj.walk():
        for i, data in enumerate(node.raw):
            if data.startswith(b"S") and data.lower().endswith(b".png"):
                old = data[5:].decode()
                name = old.replace("\\", "/").rsplit("/", 1)[-1]
                key = name
                if key not in hashes and "_LOD1_" in name:
                    key = name.replace("_LOD1_", "_")
                if key not in hashes and len(name) == 68:
                    h = name[:-4]
                    if h == "5fd2b165b4a01ebabedcf700a78f9cb5e59f6637fef1b2b19e4d5e8a0f823bc2":
                        h = "913ce9c4f906dee99fc395eacb4d2bb77f6bcfdf25803cef56d10e57783550ba"
                    options = [n for n, hh in hashes.items() if hh == h]
                    if len(options) == 1:
                        key = options[0]
                require(key in hashes and key.endswith(".png"), "Missing logical image " + key)
                node.raw[i] = prop(key)
            elif mode is not None and data[:1].decode("latin1") in ARRAY:
                plain = node.array().tobytes()
                enc = len(plain) > 128
                raw = zlib.compress(plain, mode) if enc else plain
                node.raw[i] = data[:5] + struct.pack("<II", int(enc), len(raw)) + raw
    return encode_fbx(obj, version)


def portable(source, tree):
    p = source.name
    idx, supplement = portable_index(tree, p)
    by_hash, names = input_list(source)
    normalized = {}
    for key, row in idx.items():
        if key.split("/")[0] != p:
            continue
        for n, h in row["final"].items():
            if h not in by_hash:
                normalized[h] = (key, n, row)

    @lru_cache(maxsize=2)
    def fetch(h):
        if not h:
            return b""
        if h in by_hash:
            return readfile(by_hash[h], h)
        key, n, row = normalized[h]
        start = originals(row)[n]
        if start in by_hash:
            raw = readfile(by_hash[start], start)
        elif n == "settings.json":
            ((hashid, model),) = names[row["base"] + ".fbx"]
            settings = model.parent / "settings.json"
            config = parse(settings.read_bytes()) if settings.is_file() else {}
            config["sharedAssets"] = {
                row["base"] + "_LOD1_" + role + ".png": row["base"] + "_" + role + ".png"
                for role in ("BaseColor", "Normal", "MaskMap", "ControlMask", "Emissive")
                if row["base"] + "_LOD1_" + role + ".png" not in row["final"]
            }
            raw = (json.dumps(config, ensure_ascii=False, indent=2) + "\n").encode()
        else:
            require(n.endswith(".fbx"), n)
            ((source, file),) = names[n]
            original = readfile(file, source)
            raw = localize(original, row)
            if sha(raw) != start:
                raw = localize(original, row, 1)
        require(sha(raw) == start, "Unexpected portable predecessor " + n)
        if n in row["patch"]:
            delta = row["patch"][n]
            if delta.get("atlas"):
                raw = atlas(n, raw)
            else:
                b = supplement[key + "/" + n]
                require(sha(b) == delta["delta"], key + "/" + n)
                raw = decode(raw, b, delta["size"], h)
        require(sha(raw) == h, "Portable hash mismatch " + key + "/" + n)
        return raw

    return fetch, idx
