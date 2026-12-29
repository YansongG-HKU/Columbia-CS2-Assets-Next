"""Bind the Next chapel separation to actual files, not a similarly named upstream ZIP."""

from pathlib import PurePosixPath
import numpy as np
from scipy.spatial import cKDTree
from geometry import read_mesh
from pack import parse, require, sha, ziprows
from textures import write_once

CANDIDATE = (
    "model-stage/20261224/StPaulsChapelTrial/StPauls-Next-trial-source-separated-ground-lamps-delta.zip"
)
ASSET = "NA_StPaulsChapelTrial_4x6"


def select(tree, out, inputs):
    b = tree.read(CANDIDATE)
    content = dict(ziprows(b))
    receipt = parse(content["manifest.json"])
    require(
        {n: sha(v) for n, v in content.items() if n != "manifest.json"} == receipt["files"],
        "Separation archive manifest drift",
    )
    provenance = {}
    for index, suffix in enumerate(("", "_LOD1", "_LOD2")):
        filename = ASSET + suffix + ".fbx"
        rel = "StPaulsChapelTrial/" + filename
        raw = (out / "reference" / rel).read_bytes()
        require(sha(raw) == inputs[rel], rel)
        original = read_mesh(raw)
        revised = read_mesh(content[filename])
        require(
            revised.info["axes"] == original.info["axes"]
            and revised.info["pivot_m"] == original.info["pivot_m"],
            "Chapel reference axes drift",
        )
        require(revised.info["triangles"] == receipt["body"][index], "Separation count drift")

        def positions(m):
            require((m.sizes == 3).all(), "Untriangulated chapel")
            return m.position[m.indices].reshape(-1, 9)

        start = positions(original)
        end = positions(revised)
        dist, source = cKDTree(start).query(end)
        match = dist < 0.000011
        require(int((~match).sum()) == (0 if index == 2 else 464), "Unexpected chapel edits")
        if not match.all():
            curbs = end[~match].reshape(-1, 3)
            require(curbs[:, 1].min() > -0.00001 and curbs[:, 1].max() < 0.12001, "Beyond curb height")
        ids = source[match]
        require(len(set(ids)) == len(ids), "Duplicated source faces")

        def delta(field, dim):
            old = getattr(original, field).reshape(-1, 3, dim)
            new = getattr(revised, field).reshape(-1, 3, dim)
            return float(np.abs(old[ids] - new[match]).max())

        normal_delta = delta("normal", 3)
        require(delta("uv", 2) == 0 and normal_delta <= 0.00012, "Retained corner data drift")
        destination = out / "separated" / rel
        write_once(destination, content[filename])
        provenance[rel] = {
            "archive_sha256": sha(b),
            "original_sha256": inputs[rel],
            "source": CANDIDATE,
            "original_triangles": original.info["triangles"],
            "matched_faces": len(ids),
            "added_curb_faces": int((~match).sum()),
            "normal_component_delta": normal_delta,
            "xyz_max_m": float(np.abs(start[ids] - end[match]).max()),
            "repository_sha256": sha(content[filename]),
            "folder": "separated",
        }
        inputs[rel] = sha(content[filename])
    for n in (
        "actual-ground-and-lamp-placement-plan.json",
        "actual-next-lineage-separation-proof.json",
        "manifest.json",
    ):
        write_once(out / "placement" / n, content[n])
    require(len([n for n in inputs if PurePosixPath(n).suffix == ".fbx"]) == 8, "Unexpected Next asset list")
    return provenance
