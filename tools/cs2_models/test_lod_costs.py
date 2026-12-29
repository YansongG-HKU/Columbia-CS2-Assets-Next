"""Model totals, review readback and encoded browser chunks must agree with their independent evidence."""

from base64 import b64encode
from copy import deepcopy
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from lod_costs import breakdown, by_member, cost_tags, export
from pack import sha
from review_bundle import input_bytes
from delivery import MACHINE


class CountingTests(unittest.TestCase):
    def setUp(self):
        meshes = {}
        for index, suffix in enumerate(("", "_LOD1", "_LOD2")):
            for sub, count in [("", [1400, 690, 500][index]), ("_Win", 400 if index < 2 else 600)]:
                stem = "Chapel_4x6" + suffix + sub
                meshes[stem] = dict(
                    before=dict(triangles=count + 1),
                    after=dict(triangles=count),
                    output_sha256=sha(stem.encode()),
                )
        self.family = dict(
            asset="Chapel_4x6",
            directory="batchA/Trial",
            meshes=meshes,
            body=[1400, 690, 500],
            total=[1800, 1090, 1100],
            original_body=[1401, 691, 501],
            original_total=[1802, 1092, 1102],
        )

    def test_whole_model_screens_are_not_body_limits(self):
        body = [1400, 690, 500]
        self.assertEqual(cost_tags("building", body, [1800, 899, 500]), [])
        self.assertEqual(cost_tags("building", body, [1800, 900, 500]), ["totalMid"])
        self.assertEqual(cost_tags("building", body, [1800, 899, 501]), ["totalFar"])
        self.assertEqual(cost_tags("building", body, [1800, 900, 1000]), ["totalMid", "totalFar"])
        for kind in ("prop", "bridge"):
            self.assertEqual(cost_tags(kind, body, [1800, 900, 1001]), ["extras"])
        self.assertEqual(cost_tags("building", body, [1800, 1090, 1100]), ["extras", "totalMid", "totalFar"])

    def test_totals_cross_and_full_keys(self):
        f = self.family
        parts = breakdown(f)
        self.assertEqual(parts[2], [[501, 601, 0, 0, 0], [500, 600, 0, 0, 0]])
        model = dict(
            p="Next",
            asset=f["asset"],
            id="Next/Chapel_4x6",
            kind="building",
            before=f["original_body"],
            body=f["body"],
            allBefore=f["original_total"],
            all=f["total"],
            lodParts=parts,
        )
        rows = export([model])
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[3][-6:], [500, 600, 0, 0, 0, 1100])
        wrong = deepcopy(model)
        wrong["lodParts"][0][1][2] += 1
        with self.assertRaises(ValueError):
            export([wrong])
        decoded = {
            ("Next", "", f["directory"] + "/" + stem + ".fbx", m["output_sha256"]): m["after"]["triangles"]
            for stem, m in f["meshes"].items()
        }
        with self.assertRaises(ValueError):
            by_member(f, "Columbia", decoded.copy())
        with self.assertRaises(ValueError):
            by_member(f, "Next", dict.fromkeys(decoded, 1))
        by_member(f, "Next", decoded)
        self.assertFalse(decoded)

    def test_submesh_silently_dropped_or_relabelled(self):
        for offending in ("Chapel_4x6_LOD1_Win", "Chapel_4x6_LOD2"):
            f = deepcopy(self.family)
            del f["meshes"][offending]
            with self.assertRaises(ValueError):
                breakdown(f)
        f = deepcopy(self.family)
        f["meshes"]["Chapel_4x6_LOD2_Wnd"] = {}
        with self.assertRaises(ValueError):
            breakdown(f)


class PreviewChecks(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "asset.html"

    def block(self, image, mesh):
        code = sha(image)
        frame = dict(glb=sha(mesh), bytes=len(mesh), texture=code)

        def stream(key, raw):
            return (
                b'<script type="application/octet-stream" id="chunk-'
                + key.encode()
                + b'">'
                + b64encode(raw)
                + b"</script>"
            )

        return (
            b'<script type="application/json" id="manifest">'
            + json.dumps({"frames": {"a0": frame}}).encode()
            + b"</script>"
            + stream(code, image)
            + stream("a0", gzip.compress(mesh))
        )

    def check(self, raw):
        self.path.write_bytes(raw)
        return input_bytes("spatial/Test/" + self.path.name, self.path)

    def test_decoded_payload_and_literal_paths(self):
        import base64

        # Binary data may coincidentally encode a fragment that looks like a local path.
        image = bytes.fromhex("89504e470d0a1a0a00") + base64.b64decode(b"/useRs/abcD/")
        mesh = b"glTF" + bytes(10)
        raw = self.block(image, mesh)
        self.assertIsNotNone(MACHINE.search(raw))
        self.assertEqual(self.check(raw), raw)
        bad = b"file:" + b"///example/folder"
        for broken in (
            bad + raw,
            raw + bad,
            self.block(image + bad, mesh),
            self.block(image, mesh + bad),
            raw.replace(b64encode(image), b64encode(image + b"a")),
            raw.replace(b"chunk-a0", b"chunk-b0"),
            raw[: raw.rindex(b"<script ")],
            raw + raw[raw.rindex(b"<script ") :],
        ):
            with self.assertRaises(ValueError):
                self.check(broken)


if __name__ == "__main__":
    unittest.main()
