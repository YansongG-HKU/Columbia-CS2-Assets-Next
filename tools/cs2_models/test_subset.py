"""Synthetic offline ZIPs with a shared map owned by a different model."""

import json
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile, ZipInfo

from asset_subset import open_project
from pack import sha
from replay import FORMAT
from texture_bindings import ROLES, inventory


def encode(doc):
    return json.dumps(doc).encode("utf-8")


class SelectionTests(unittest.TestCase):
    def setUp(self):
        area = TemporaryDirectory()
        self.addCleanup(area.cleanup)
        self.root = Path(area.name)
        self.path = self.root / "models.zip"
        self.dest = self.root / "pick"
        self.files = {}
        self.aliases = {}
        self.folders = {"One": "batch/A", "Two": "batch/B"}
        for stem, directory in self.folders.items():
            aliases = self.aliases[stem] = {}
            for suffix in ("", "_LOD1", "_LOD2"):
                self.files[f"{directory}/{stem}{suffix}.fbx"] = (stem + suffix).encode()
                for role in ROLES:
                    key = f"{stem}{suffix}_{role}.png"
                    if role == "Normal" and stem == "One":
                        aliases[key] = "../B/Two_Normal.png"
                    elif suffix:
                        aliases[key] = f"{stem}_{role}.png"
                    else:
                        self.files[directory + "/" + key] = key.encode()
        self.files["batch/A/One_Win.fbx"] = b"glass"

    def make(self, *, review=False, credits=True, extra=None, tamper="", stale=False):
        for stem, directory in self.folders.items():
            self.files[directory + "/settings.json"] = encode({"sharedAssets": self.aliases[stem]})
        meta = dict(project="Columbia", revision="b" * 40, editor="untested", release="not approved")
        doc = dict(
            **meta,
            format=FORMAT,
            parts={"changes.zip.part001": "e" * 64},
            source_complete=True,
            withheld={},
            files={p: dict(size=len(raw), sha256=sha(raw), patch="c" * 64) for p, raw in self.files.items()},
        )
        status = dict(**meta, families=2, index_sha256="f" * 64 if stale else sha(encode(doc)))
        table = "project,asset,directory,source_revision,FBX_count,physical_maps_used\n" + "".join(
            f"Columbia,{name},{folder},{meta['revision']},{4 if name == 'One' else 3},5\n"
            for name, folder in self.folders.items()
        )
        qa = "records/Columbia/QA/" if review else "QA/"
        with ZipFile(self.path, "w") as z:
            for path, raw in self.files.items():
                z.writestr("Ready/Columbia/" + path, raw if path != tamper else b"!" * len(raw))
            z.writestr(qa + "models.csv", table.encode("utf-8-sig"))
            z.writestr(qa + "index.json", encode(doc))
            z.writestr(qa + "validation.json", encode(status))
            if credits:
                z.writestr(qa + "CREDITS.md", b"author and terms")
            if extra:
                z.writestr(extra, b"addition")
        return sha(self.path.read_bytes())

    def copy(self, pin, names=("One",), project="Columbia"):
        with open_project(self.path, pin, project) as catalog:
            return catalog.extract(names, self.dest)

    def test_physical_paths_and_settings_must_agree(self):
        manifest = {k: sha(v) for k, v in self.files.items()}
        textures = {}
        for tier in ("", "_LOD1", "_LOD2"):
            for role in ROLES:
                path = "batch/B/Two_Normal.png" if role == "Normal" else f"batch/A/One_{role}.png"
                textures[f"One{tier}_{role}.png"] = dict(path=path, output_sha256=manifest[path])
        family = dict(asset="One", directory="batch/A", textures=textures)
        cfg = {"sharedAssets": self.aliases["One"]}
        rows, external = inventory("Columbia", family, cfg, manifest)
        self.assertEqual(len(rows), 15)
        self.assertEqual(sum(r[7] == "1" for r in rows), 3)
        self.assertEqual(external, ["batch/B/Two_Normal.png"])
        self.assertEqual([r[2] for r in rows if r[7] == "1"], ["Main", "LOD1", "LOD2"])
        textures["One_LOD1_Normal.png"]["output_sha256"] = "0" * 64
        self.assertRaises(ValueError, inventory, "Columbia", family, cfg, manifest)

    def test_one_with_relative_map_and_submesh(self):
        pin = self.make()
        record = self.copy(pin)
        self.assertEqual(record, json.loads((self.dest / "selection.json").read_bytes()))
        self.assertEqual(record["archive_sha256"], pin)
        self.assertEqual((self.dest / "CREDITS.md").read_bytes(), b"author and terms")
        files = self.dest / "Ready" / "Columbia"
        self.assertEqual({p.name for p in (files / "batch/B").iterdir()}, {"Two_Normal.png"})
        for k, raw in self.files.items():
            if k.startswith("batch/A/") or k.endswith("Two_Normal.png"):
                self.assertEqual((files / k).read_bytes(), raw)
        self.assertRaises(ValueError, self.copy, pin, ["Two"])
        self.assertEqual(record, json.loads((self.dest / "selection.json").read_bytes()))

    def test_multi_review(self):
        result = self.copy(self.make(review=True), ["Two", "One"])
        self.assertEqual(set(result["files"]), {"Ready/Columbia/" + p for p in self.files} | {"CREDITS.md"})

    def test_pin_membership_and_names(self):
        pin = self.make()
        for names in ([], ["One", "One"], ["one"], ["unknown"]):
            self.assertRaises(ValueError, self.copy, pin, names)
        self.assertRaises(ValueError, self.copy, pin, ["One"], "Penn")
        self.assertRaises(ValueError, self.copy, "0" * 64)
        self.assertFalse(self.dest.exists())

    def test_corrupt_copy_cleanup(self):
        pin = self.make(tamper="batch/B/Two_Normal.png")
        self.assertRaisesRegex(ValueError, "Different bytes", self.copy, pin)
        self.assertEqual(list(self.root.iterdir()), [self.path])

    def test_models_require_all_tiers_and_attribution(self):
        self.assertRaises(ValueError, self.copy, self.make(credits=False))
        self.assertRaises(ValueError, self.copy, self.make(stale=True))
        del self.files["batch/A/One_LOD2.fbx"]
        self.assertRaises(ValueError, self.copy, self.make())
        self.assertFalse(self.dest.exists())

    def test_dangerous_members(self):
        link = ZipInfo("link.png")
        link.external_attr = (stat.S_IFLNK | 0o644) << 16
        for extra in (link, "../folder", "qa/INDEX.JSON", "Ready/Columbia/unlisted.png"):
            self.assertRaises(ValueError, self.copy, self.make(extra=extra))
        self.assertFalse(self.dest.exists())

    def test_alias_constraints(self):
        for value in (
            "../../../B/Two_Normal.png",
            "../B/Two_BaseColor.png",
            "./One_Normal.png",
            "ghost/../../B/Two_Normal.png",
            r"..\B\Two_Normal.png",
            "../B/missing_Normal.png",
        ):
            with self.subTest(value=value):
                self.aliases["One"]["One_LOD1_Normal.png"] = value
                self.assertRaises(ValueError, self.copy, self.make())
        del self.aliases["One"]["One_LOD1_Normal.png"]
        self.assertRaises(ValueError, self.copy, self.make())
        self.assertFalse(self.dest.exists())


if __name__ == "__main__":
    unittest.main()
