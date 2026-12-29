"""Use the repository's portable FBX checkpoint for Columbia sculpture props."""

from io import BytesIO
import re

from PIL import Image
from pack import parse, require, sha
from textures import bindings, write_once

BASE = "model-qa/20261224/"
ROOT = BASE + "sculptures/"
RECEIPT = ROOT + "PORTABLE-FBX.md"
ORIGINAL = BASE + "independent-sculptures.md"
ASSETS = {
    "ColumbiaAlmaMaterScan": ("AlmaMater", (26640, 7078, 500)),
    "NA_PhilosophyHall_RodinThinker": ("Thinker", (28186, 6612, 638)),
}


def inventory(document):
    lines = re.findall(r"(?m)^([0-9a-f]{64})  ([^ \r\n]+)\r?$", document.decode())
    table = {path: h for h, path in lines}
    require(len(lines) == len(table), "Duplicate sculpture manifest entry")
    return table


def select(tree, out, inputs):
    """Trust portable identities explicitly. Never infer identity from a filename."""
    from geometry import read_mesh

    original = inventory(tree.read(ORIGINAL))
    portable = inventory(tree.read(RECEIPT))
    require(len(portable) == 6, "Incomplete portable sculpture inventory")
    result = {}
    for stem, (key, triangles) in ASSETS.items():
        folder = f"batch02/{stem}"
        config = parse((out / "reference" / folder / "settings.json").read_bytes())
        targets = bindings(folder, stem, config, inputs)
        for level, total in enumerate(triangles):
            tier = "" if not level else "_LOD" + str(level)
            name = f"{stem}{tier}.fbx"
            rel = folder + "/" + name
            label = key + "/" + name
            path = ROOT + key + ("/LOD2/" if level == 2 else "/Main-LOD1/") + name
            content = tree.read(path)
            digest = sha(content)
            require(inputs[rel] == original[label] and digest == portable[label], label)
            require(read_mesh(content).info["triangles"] == total, label)
            if digest != inputs[rel]:
                write_once(out / "reference" / rel, content)
                result[rel] = {
                    "archive_sha256": inputs[rel],
                    "git_blob": tree.entries[path],
                    "repository_sha256": digest,
                    "receipt": RECEIPT,
                    "source": path,
                    "triangles": total,
                    "maps_rgba_checked": 10,
                }
                inputs[rel] = digest
        # The compact PNGs can have different encodings or be aliases.
        # Compare every decoded RGBA byte to the maps next to the chosen FBX.
        maps = [n for n in targets if "_LOD1_" not in n]
        require(len(maps) == 10, "Sculpture map family changed")
        for name in maps:
            path = ROOT + key + ("/LOD2/" if "_LOD2_" in name else "/Main-LOD1/") + name
            current = (out / "reference" / targets[name]).read_bytes()
            require(sha(current) == inputs[targets[name]], name)
            with Image.open(BytesIO(tree.read(path))) as source, Image.open(BytesIO(current)) as candidate:
                require(
                    source.size == candidate.size
                    and source.convert("RGBA").tobytes() == candidate.convert("RGBA").tobytes(),
                    "Sculpture map differs from checkpoint " + name,
                )
    require(len(result) == 4, "Unexpected set of portable substitutions")
    return result
