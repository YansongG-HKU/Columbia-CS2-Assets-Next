"""Generate local interactive views outside all import directories.

The browser needs no filesystem API or server. Each page embeds its own
review geometry, textures and diagnostics, loading a single tier at a time.
"""

import argparse
import html
import json
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile

import numpy as np

from model_report import NAMES
from orbit_data import encoded, stages
from orbit_integrity import runtime
import orbit_groups
import pane_contacts
import pane_views
import grade_view
from pack import parse, sha, require, check_name
from scope import validate_scope


def write_page(home, project, key, entry, cache, sources, exposure, manifest):
    check_name(key)
    require("/" not in key and key == entry["asset"], "Viewer asset")
    frames = {}
    blocks = {}
    limits = np.array(
        [[row[k]["min_m"], row[k]["max_m"]] for row in entry["meshes"].values() for k in ("before", "after")]
    )
    lo, hi = limits[:, 0].min(0), limits[:, 1].max(0)
    for tag, (frame, geom) in sources.items():
        level = int(tag[1])
        texture = frame["recipe"]["texture"]
        img = cache / (texture + ".png")
        with img.open("rb") as fp:
            width, height = struct.unpack(">II", fp.read(24)[16:24])
        parts = frame["recipe"]["meshes"]
        windows = [s for s in parts if s["kind"] == "Win"]
        hidden = []
        local = []
        if tag[0] == "a" and windows:
            check = exposure[windows[0]["name"]]
            local = check["not_observed_faces"]
            require(all(0 <= t < windows[0]["triangles"] for t in hidden + local), "Stale face diagnosis")
        subject = "original_total" if tag.startswith("b") else "total"
        require(sum(s["triangles"] for s in parts) == entry[subject][level], "Preview count")
        frames[tag] = dict(
            meshes=parts,
            texture=texture,
            side=[width, height],
            glb=frame["glb_sha256"],
            bytes=frame["unpacked"],
            hidden=hidden,
            local=local,
            previewNormals=frame["preview_only_normals"],
        )
        blocks[tag] = (geom, frame["gzip_sha256"])
        blocks[texture] = (img, texture)
    require(set(frames) == {"a0", "a1", "a2", "b0", "b1", "b2"}, "Incomplete orbit family")
    data = dict(
        id=project + "/" + key,
        asset=key,
        project=project,
        group=NAMES[project],
        bounds=[lo.tolist(), hi.tolist()],
        frames=frames,
        sightlines=pane_views.inspect(home / "Ready" / project, entry, frames, exposure),
        ground=grade_view.inspect(home, project, entry, frames, manifest),
        crossings=pane_contacts.inspect(home / "Ready" / project / check_name(entry["directory"]), frames),
    )
    data["sightGrid"] = pane_views.GRID if data["sightlines"] else None
    from oculus import ASSET, ACTION

    if key == ASSET:
        require(project in ("Next", "Columbia"), "Unexpected chapel project")
        face_ids = [
            entry["meshes"][key + level]["details"][ACTION]["aperture"]["faces"]
            for level in ("", "_LOD1", "_LOD2")
        ]
        for i, ids in enumerate(face_ids):
            rays = data["sightlines"]["a" + str(i)]["rays"]
            require(
                len(ids) == len(set(ids)) == 18 and all(rays[index] for index in ids),
                "Missing visible oculus glass",
            )
        data["oculus"] = dict(target=[0, 16.6, 16.5], faces=face_ids)
    receipt = write_document(home, data, blocks, {k: f["glb"] for k, f in frames.items()})
    return receipt, (frames, blocks)


def write_document(home, data, blocks, stages):
    site = home / "spatial"
    key = data["asset"]
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    template = (Path(__file__).with_name("viewer") / "page.html").read_text(encoding="utf-8-sig")
    prefix, post = (
        template.replace("__ASSET__", html.escape(key)).replace("__INFO__", raw).split("__CHUNKS__")
    )
    page = site / check_name(data["id"] + ".html")
    page.parent.mkdir(parents=True, exist_ok=True)
    require(page.resolve().is_relative_to(site.resolve()), "Unexpected review output")
    with NamedTemporaryFile("wb", dir=page.parent, prefix="composing-", suffix=".tmp", delete=False) as out:
        out.write(prefix.encode())
        for name, (path, digest) in blocks.items():
            out.write(f'<script type="application/octet-stream" id="chunk-{name}">'.encode())
            out.write(encoded(path, digest))
            out.write(b"</script>\n")
        out.write(post.encode())
    Path(out.name).replace(page)
    return dict(
        path=page.relative_to(home).as_posix(),
        sha256=sha(page.read_bytes()),
        bytes=page.stat().st_size,
        stages=stages,
    )


def generate(home, cache, projects):
    site = home / "spatial"
    record = dict(runtime=runtime(site), sources={}, models={}, groups={})
    require(not cache.resolve().is_relative_to((home / "Ready").resolve()), "No cache inside Project Root")
    for p in projects:
        root = home / p
        build = parse((root / "build.json").read_bytes())
        manifest = validate_scope(root, build)
        exp = parse((root / "exposure.json").read_bytes())
        require(
            build["project"] == p and exp["build_sha256"] == sha((root / "build.json").read_bytes()),
            "Different window evidence",
        )
        record["sources"][p] = {f: sha((root / f).read_bytes()) for f in ("build.json", "exposure.json")}
        catalog = {}
        for key, entry in build["families"].items():
            sources = stages(entry, root, home / "Ready" / p, cache, manifest)
            row, catalog[key] = write_page(
                home, p, key, entry, cache, sources, exp["families"][key], manifest
            )
            record["models"][p + "/" + key] = row
            print(p, key, row["bytes"], flush=True)
        if p in orbit_groups.PROJECTS:
            orbit_groups.generate(home, p, build, catalog, record, write_document, cache)
    csv, _ = pane_contacts.table(home, record)
    (home / "window-crossings.csv").write_bytes(csv)
    record["window_crossings_sha256"] = sha(csv)
    lines, _ = pane_views.table(home, record)
    (home / "window-sightlines.csv").write_bytes(lines)
    record["sightlines_sha256"] = sha(lines)
    grade, _ = grade_view.table(home, record)
    (home / "ground.csv").write_bytes(grade)
    record["ground_sha256"] = sha(grade)
    (site / "pages.json").write_text(json.dumps(record, sort_keys=True, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("home", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("projects", nargs="*", default=list(NAMES))
    cmd = cli.parse_args()
    generate(cmd.home, cmd.cache, cmd.projects)
