"""Full-body window sight lines, independent of the half-metre foreground screen."""

import csv
from io import StringIO
from itertools import product
import json

import numpy as np
from PIL import Image
import trimesh

from exposure import AZIMUTHS, ELEVATIONS, displayed, exterior_witnesses
from geometry import read_mesh
from pack import check_name, require, sha
from pane_contacts import layers
from support import DENSE

# Give narrow courtyards and low eaves a second pass, including nearly horizontal sight lines.
EXTRA_AZ = (0, -7, 7, -22, 22, -28, 28, -42, 42, -57, 57, -72, 72, -77, 77, -83, 83, -87, 87)
EXTRA_EL = (2, 5, 10, 20, 25, 35, 40, 50, 55, 65, 70, 80, 88)
VIEWS = list(product(AZIMUTHS, ELEVATIONS)) + list(product(EXTRA_AZ, EXTRA_EL))
FIRST = len(AZIMUTHS) * len(ELEVATIONS) * len(DENSE)
MARGIN = 0.0001
GRID = dict(samples=[list(x) for x in DENSE], directions=[list(x) for x in VIEWS])


def triangles(mesh):
    return mesh.position[mesh.indices.reshape(-1, 3)]


def inside_clearance(walls, pane):
    """Sufficient interior test for a closed, consistently oriented triangle mesh.

    Positive separation on even one unit axis per pair bounds the distance
    everywhere on the pane from below. With no boundary crossing, a single
    winding-number measurement applies to the entire connected triangle.
    """
    center = pane.mean(0)
    v = walls - center
    lengths = np.linalg.norm(v, axis=2)
    if (lengths <= MARGIN).any():
        return 0.0
    a, b, c = (v / lengths[:, :, None]).transpose(1, 0, 2)
    angle = np.arctan2((np.cross(a, b) * c).sum(1), 1 + (a * b + b * c + c * a).sum(1)).sum()
    if not np.isclose(angle, 2 * np.pi, rtol=0, atol=1.0e-8):
        return 0.0
    coarse = np.maximum(walls.min(1) - pane.max(0), pane.min(0) - walls.max(1)).max(1)
    touch = coarse <= MARGIN
    if touch.any():
        points = walls[touch]
        sides = np.roll(points, -1, axis=1) - points
        edges = np.roll(pane, -1, axis=0) - pane
        normal = np.cross(edges[0], edges[1])
        axes = np.concatenate(
            [
                np.cross(sides[:, 0], sides[:, 1])[:, None],
                np.broadcast_to(normal, (len(points), 1, 3)),
                np.cross(sides[:, :, None], edges[None, None, :, :]).reshape(-1, 9, 3),
            ],
            axis=1,
        )
        axes /= np.maximum(np.linalg.norm(axes, axis=2, keepdims=True), 1.0e-15)
        x = (points - center) @ axes.transpose(0, 2, 1)
        y = (pane - center) @ axes.transpose(0, 2, 1)
        coarse[touch] = np.maximum(x.min(1) - y.max(1), y.min(1) - x.max(1)).max(1)
    return float(coarse.min())


def enclosed(body, panes, candidates):
    """Report only complete triangles inside individually closed outward shells.

    Exact position welds only. Ignore open and nonmanifold geometry, alpha-tested
    bodies and shells over 1,024 faces. This is a sufficient test, not a census.
    """
    if not len(candidates):
        return []
    vertices, inv = np.unique(body.reshape(-1, 3), axis=0, return_inverse=True)
    mesh = trimesh.Trimesh(vertices=vertices, faces=inv.reshape(-1, 3), process=False, validate=False)
    ids = np.array(candidates, dtype=int)
    lower = panes[ids].min(1)
    upper = panes[ids].max(1)
    pieces = trimesh.graph.connected_components(
        mesh.face_adjacency, nodes=np.arange(len(body)), min_len=4, engine="scipy"
    )
    covers = []
    for faces in pieces:
        if len(faces) > 1024:
            continue
        walls = body[faces]
        inside = (lower > walls.min((0, 1)) + MARGIN).all(1) & (upper < walls.max((0, 1)) - MARGIN).all(1)
        if not inside.any():
            continue
        part = mesh.submesh([faces], append=True, repair=False)
        if not part.is_volume or part.euler_number != 2 or part.area_faces.min() <= 1e-12:
            continue
        n = part.face_normals
        plane = (n * part.triangles[:, 0]).sum(1)
        if (part.vertices @ n.T - plane).max() > 1e-8:
            for i in ids[inside]:
                depth = inside_clearance(walls, panes[i])
                if depth > MARGIN:
                    covers.append([int(i), int(min(faces)), len(faces), round(depth, 9)])
            continue
        for chunk in np.array_split(ids[inside], max(1, int(np.ceil(inside.sum() / 256)))):
            gap = (plane - panes[chunk] @ n.T).min((1, 2))
            for i, depth in zip(chunk, gap, strict=True):
                if depth > MARGIN:
                    covers.append([int(i), int(min(faces)), len(faces), round(float(depth), 9)])
    return sorted(covers)


def measure(body, win, clipped=False):
    xyz = triangles(win)
    ids = np.arange(len(xyz))
    first = exterior_witnesses(body, win, ids)
    unknown = [i for i in range(len(ids)) if str(i) not in first]
    other = exterior_witnesses(body, win, unknown, EXTRA_AZ, EXTRA_EL)
    covers = [] if clipped else enclosed(triangles(body), xyz, unknown)
    require(not ({face for face, *_ in covers} & set(map(int, other))), "Ray went through a closed shell")
    codes = [0] * len(ids)
    for index, (sample, az, h) in (first | other).items():
        codes[int(index)] = 1 + sample + len(DENSE) * VIEWS.index((az, h))
    unseen = np.flatnonzero(np.array(codes) == 0)
    area = 0.5 * np.linalg.norm(np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]), axis=1)
    largest = sorted(unseen.tolist(), key=lambda i: (-area[i], i))[:48]
    return dict(
        rays=codes,
        inside=covers,
        cutout=clipped,
        area=round(float(area.sum()), 8),
        unresolved=round(float(area[unseen].sum()), 8),
        largest=[[i, round(float(area[i]), 9)] for i in largest],
    )


def inspect(ready, entry, frames, exposure):
    """Store single-building results outside the copyable assembly frame metadata."""
    results = {}
    directory = ready / check_name(entry["directory"])

    def load(row):
        raw = (directory / check_name(row["name"] + ".fbx")).read_bytes()
        require(sha(raw) == row["sha256"], "Sight-line input drift")
        mesh = read_mesh(raw)
        require(
            (mesh.sizes == 3).all() and len(mesh.sizes) == row["triangles"], "Non-triangular sight-line input"
        )
        return mesh

    for tag in ("a0", "a1", "a2"):
        frame = frames[tag]
        b, w = layers(frame["meshes"])
        if not w:
            continue
        body = load(b)
        base = entry["textures"][b["name"] + "_BaseColor.png"]
        require(frame["texture"] == base["output_sha256"], "Different surface texture")
        clipped = bool(base["after"].get("clipped"))
        if clipped:
            path = ready / check_name(base["path"])
            require(sha(path.read_bytes()) == frame["texture"], "Different cutout")
            with Image.open(path) as image:
                body = displayed(body, base, image)
        item = measure(body, load(w), clipped)
        prior = exposure[w["name"]]["no_upper_witness_faces"]
        require(
            all(0 <= i < len(item["rays"]) and not 0 < item["rays"][i] <= FIRST for i in prior),
            "Earlier aperture evidence drift",
        )
        frame["hidden"] = [i for i, c in enumerate(item["rays"]) if not c]
        results[tag] = item
    return results


HEADER = (
    "project body body_sha256 window_sha256 base_color_sha256 cutout window_triangles pane_area_m2 "
    "clear_77 additional_clear_247 no_clear_sample unresolved_area_m2 enclosed_triangles "
    "max_enclosure_lower_bound_m largest_unresolved_face largest_unresolved_m2 observations_sha256"
).split()


def validate(info, frame, body, window):
    rays = info["rays"]
    require(
        len(rays) == window["triangles"]
        and all(type(c) is int and 0 <= c <= len(VIEWS) * len(DENSE) for c in rays),
        "Invalid ray codes",
    )
    lost = [i for i, c in enumerate(rays) if not c]
    require(
        frame["hidden"] == lost
        and 0 <= info["unresolved"] <= info["area"]
        and (bool(lost) or not info["unresolved"]),
        "Mismatched sight lines",
    )
    unknown = set(lost)
    biggest = info["largest"]
    require(
        len(biggest) == min(48, len(unknown))
        and len(set(i for i, _ in biggest)) == len(biggest)
        and all(
            type(i) is int and i in unknown and 0 <= area <= info["unresolved"] + 1e-8 for i, area in biggest
        )
        and sum(area for _, area in biggest) <= info["unresolved"] + 1e-7
        and all(a[1] >= b[1] for a, b in zip(biggest, biggest[1:])),
        "Invalid aperture ranking",
    )
    shells = info["inside"]
    require(
        type(info["cutout"]) is bool
        and not (info["cutout"] and shells)
        and shells == sorted(shells)
        and len(set((i, j) for i, j, *_ in shells)) == len(shells)
        and all(
            type(i) is int
            and i in unknown
            and type(j) is int
            and 0 <= j < body["triangles"]
            and type(k) is int
            and 4 <= k <= min(body["triangles"] - j, 1024)
            and MARGIN <= d < 1e6
            for i, j, k, d in shells
        ),
        "Unexpected enclosure",
    )
    return dict(
        triangles=len(rays),
        area=info["area"],
        extra=sum(c > FIRST for c in rays),
        unknown=len(lost),
        unresolved=info["unresolved"],
        inside=len({i for i, *_ in shells}),
    )


def table(home, pages):
    from orbit_groups import descriptor

    buf = StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(HEADER)
    models = {}
    for key, meta in sorted(pages["models"].items()):
        require(meta["path"] == "spatial/" + check_name(key) + ".html", key)
        d = descriptor(home / meta["path"])
        require(d["id"] == key == d["project"] + "/" + d["asset"], key)
        require(d["sightGrid"] == (GRID if d["sightlines"] else None), "Aperture grid drift")
        counts = {}
        for tag in ("a0", "a1", "a2"):
            frame = d["frames"][tag]
            body, win = layers(frame["meshes"])
            if not win:
                continue
            info = d["sightlines"][tag]
            t = counts[tag] = validate(info, frame, body, win)
            fingerprint = sha(json.dumps(info, sort_keys=True, separators=(",", ":")).encode())
            writer.writerow(
                [
                    d["project"],
                    body["name"],
                    body["sha256"],
                    win["sha256"],
                    frame["texture"],
                    int(info["cutout"]),
                    t["triangles"],
                    t["area"],
                    t["triangles"] - t["extra"] - t["unknown"],
                    t["extra"],
                    t["unknown"],
                    t["unresolved"],
                    t["inside"],
                    max((r[-1] for r in info["inside"]), default=""),
                    *(info["largest"][0] if info["largest"] else ["", ""]),
                    fingerprint,
                ]
            )
        require(counts.keys() == d["sightlines"].keys(), "Window sight-line scope drift")
        models[key] = counts
    return buf.getvalue().encode("utf-8-sig"), models
