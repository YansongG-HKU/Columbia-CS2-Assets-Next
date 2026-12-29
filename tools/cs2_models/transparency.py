"""Audit all alpha-clipped base colours on the actual projected triangles.

Base-level texel centres and triangle centroids are deterministic witnesses,
not a filtered or mipmapped shader simulation.
"""

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image

from cutouts import displayed
from geometry import area_uv, read_mesh
from lod import raster
from pack import require, parse, sha
from preview import original
from scope import validate_scope


def covered(mesh, alpha):
    size = len(alpha)
    tri = mesh.uv[mesh.triangles()]
    # Only the UV union is needed for coverage. Collapse identical charts first.
    uv = np.unique(tri, axis=0)
    flip = area_uv(uv) < 0
    uv[flip] = uv[flip, ::-1]
    screen = np.zeros((uv.size // 2, 3))
    screen[:, :2] = (uv.reshape(-1, 2) * [1.0, -1.0] + [0.0, 1.0]) * size - 0.5
    faces = np.arange(len(screen), dtype=np.int32).reshape(-1, 3)
    hit, depth = raster(screen, faces, np.ones(len(faces), bool), size)
    del depth
    invisible = alpha < 128
    centers = uv.mean(1)
    x, y = np.clip((centers * size).astype(int), 0, size - 1).T
    return dict(
        uv_triangles=len(tri),
        distinct=len(uv),
        covered_pixels=int((hit >= 0).sum()),
        transparent_inside=int(((hit >= 0) & invisible).sum()),
        transparent_centers=int(invisible[size - 1 - y, x].sum()),
    )


def check(mesh, record, path):
    with Image.open(path) as image:
        alpha = np.asarray(image.getchannel("A"))
        shown = displayed(mesh, record, image)
        stats = covered(shown, alpha)
        if mesh is not shown:
            stats["before_expansion"] = covered(mesh, alpha)
    stats["alpha_below_half"] = int((alpha < 128).sum())
    return stats


def audit(evidence, root):
    build = parse((evidence / "build.json").read_bytes())
    manifest = validate_scope(evidence, build)
    rows = {}
    for key, info in build["families"].items():
        raw = None
        for i, suffix in enumerate(("", "_LOD1", "_LOD2")):
            stem = key + suffix
            texture = info["textures"][stem + "_BaseColor.png"]
            if not (texture["after"].get("clipped") or texture["before"].get("clipped")):
                continue
            row = rows[stem] = {}
            for stage in ("before", "after"):
                if not texture[stage].get("clipped"):
                    continue
                if stage == "before":
                    raw = raw or original(info, evidence, manifest)
                    fbx, png = raw[0][stem], raw[1][i]
                    rec = {"changes": []}
                else:
                    fbx = root / info["directory"] / (stem + ".fbx")
                    png = root / texture["path"]
                    require(
                        sha(fbx.read_bytes()) == info["meshes"][stem]["output_sha256"]
                        and sha(png.read_bytes()) == texture["output_sha256"],
                        stem,
                    )
                    rec = texture
                stats = check(read_mesh(fbx.read_bytes()), rec, png)
                require(stats["alpha_below_half"] == texture[stage]["clipped"], "Alpha manifest changed")
                row[stage] = dict(fbx=sha(fbx.read_bytes()), png=sha(png.read_bytes()), **stats)
            print(
                stem,
                [(k, v["transparent_inside"], v["transparent_centers"]) for k, v in row.items()],
                flush=True,
            )
    report = dict(project=build["project"], revision=build["revision"], meshes=rows)
    problems = [
        stem
        for stem, r in rows.items()
        for item in r.values()
        if item["transparent_inside"] or item["transparent_centers"]
    ]
    require(not problems, "Unresolved transparent geometry " + str(problems))
    (evidence / "alpha-coverage.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("home", type=Path)
    p.add_argument("projects", nargs="+")
    args = p.parse_args()
    for project in args.projects:
        audit(args.home / project, args.home / "Ready" / project)
