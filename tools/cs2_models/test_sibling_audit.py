"""Round trip tiny, authored fixtures. No external model archive is needed."""

from copy import deepcopy
from io import BytesIO
from struct import pack
import unittest
import zlib

from PIL import Image
import zstandard as zstd

from pack import sha
from sibling_audit import replay, study
from sibling_data import decode_alt, unpack, png_stream, write_stream, xor_bytes


def compressed(data):
    return zstd.ZstdCompressor(write_checksum=True).compress(data)


class Store:
    def __init__(self, values):
        self.read = values.__getitem__


class SiblingTests(unittest.TestCase):
    def test_two_step_chain_rejects_drift(self):
        original = b"original"
        base = {sha(original): original}
        files = {"first": compressed(b"Rsecond"), "next": compressed(b"Rthird")}

        def job(path, src, out):
            return dict(
                original=sha(src),
                output=sha(out),
                delta=sha(files[path]),
                size=len(out),
                compressed=len(files[path]),
                codec="stream",
            )

        records = {"first": job("first", original, b"second"), "next": job("next", b"second", b"third")}
        reader = Store(files)
        build = replay(reader, records, base.__getitem__, base.keys())
        self.assertEqual(build("next"), b"third")
        for change in [dict(delta="bad"), dict(size=3), dict(compressed=1), dict(output="stale")]:
            invalid = deepcopy(records)
            invalid["next"].update(change)
            with self.assertRaises(ValueError):
                replay(reader, invalid, base.__getitem__, base.keys())("next")
        records["first"]["original"] = sha(b"third")
        with self.assertRaisesRegex(ValueError, "Circular"):
            replay(reader, records, base.__getitem__, base.keys())("next")

    def test_binary_sections_and_bad_span(self):
        body = b"unit" * 11
        want = b"xx" + zlib.compress(body, 9) + b"yy"
        for style in (b"F", b"D"):
            data = compressed(body) if style == b"D" else body
            head = style + pack("<III", 1, 2, len(body))
            if style == b"D":
                head += pack("<I", len(data))
            self.assertEqual(decode_alt(b"", head + b"xx" + data + b"yy"), want)
            with self.assertRaises(ValueError):
                decode_alt(b"", head + b"xx" + data[:-1])
        with self.assertRaises(ValueError):
            decode_alt(b"", b"?")
        self.assertEqual(xor_bytes(b"abc", b"ab"), b"\0\0c")
        self.assertEqual(xor_bytes(b"12", b"123"), bytes(2))

    def test_png_filter_roundtrip_and_integrity(self):
        buf = BytesIO()
        Image.new("RGB", (7, 7), (22, 44, 88)).save(buf, format="PNG")
        data = buf.getvalue()
        prefix, rows, tail = png_stream(data)
        expected = write_stream(prefix, rows, tail)
        for patch in (b"I" + rows, b"P" + bytes(len(rows))):
            self.assertEqual(decode_alt(data, patch), expected)
        self.assertEqual(study(expected, "probe.png")["png"], [7, 7])
        with self.assertRaises(ValueError):
            decode_alt(data, b"Ix")
        broken = bytearray(data)
        broken[-5] ^= 1
        with self.assertRaises(ValueError):
            png_stream(broken)

    def test_no_extra_frames_or_unknown_members(self):
        one = compressed(b"one")
        self.assertEqual(unpack(one), b"one")
        with self.assertRaises(zstd.ZstdError):
            unpack(one + one)
        with self.assertRaises(ValueError):
            study(b"{}", "bad.blend")

    def test_historical_budget_uses_just_the_three_bodies(self):
        from sibling_register import version_row

        names = ["Hall.fbx", "Hall_LOD1.fbx", "Hall_LOD2.fbx", "Hall_LOD2_Win.fbx"]
        files = {n: sha(n.encode()) for n in names}
        rows = {
            h: dict(triangles=t, flags=[])
            for h, t in zip(files.values(), (2000, 999, 500, 2400), strict=True)
        }

        def emit():
            return version_row("Penn/One", "Hall", "candidates/v1", "abc", None, files, rows)

        self.assertEqual(emit()[6:13], [2000, 999, 500, 2000, 999, 2900, ""])
        rows[files["Hall_LOD1.fbx"]]["triangles"] = 1000
        rows[files["Hall_LOD2.fbx"]]["triangles"] = 501
        self.assertEqual(emit()[-2], "mid|far")
        files["Hall_LOD3.fbx"] = files.pop("Hall_LOD2_Win.fbx")
        with self.assertRaises(ValueError):
            emit()
        files.pop("Hall_LOD3.fbx")
        files.pop("Hall_LOD1.fbx")
        with self.assertRaises(ValueError):
            emit()

    def test_ready_tiers_pin_byte_identity_and_all_submeshes(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from sibling_register import selection, same_tiers

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a").mkdir()
            meshes = {}
            outputs = {}
            for name, n in zip(
                ("Hall", "Hall_LOD1", "Hall_LOD2", "Hall_LOD2_Win"), (2001, 1000, 499, 620), strict=True
            ):
                path = "a/" + name + ".fbx"
                buf = name.encode()
                (root / path).write_bytes(buf)
                outputs[path] = sha(buf)
                meshes[name] = dict(output_sha256=sha(buf), after=dict(triangles=n))
            record = dict(
                asset="Hall",
                directory="a",
                kind="building",
                review=[],
                meshes=meshes,
                body=[2001, 1000, 499],
                total=[2001, 1000, 1119],
            )
            values, hashes = selection(root, "Hall", record, outputs)
            self.assertEqual(values[:6], [*record["body"], *record["total"]])
            files = {"Alt.fbx": hashes[0], "Alt_LOD1.fbx": sha(b"another"), "Alt_LOD2.fbx": hashes[2]}
            self.assertEqual(same_tiers(files, "Alt", hashes), "near|far")
            record["total"][2] -= 1
            with self.assertRaises(ValueError):
                selection(root, "Hall", record, outputs)
            record["total"][2] += 1
            (root / "a/Hall_LOD2_Win.fbx").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                selection(root, "Hall", record, outputs)


if __name__ == "__main__":
    unittest.main()
