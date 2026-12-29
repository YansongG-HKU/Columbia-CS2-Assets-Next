"""Locate each unmatched assembly point against both original and revised geometry."""

import numpy as np
from scipy.spatial import cKDTree
from trimesh.triangles import closest_point
from geometry import read_mesh
from pack import require, parse, sha, check_name

COLUMNS = [
    "group",
    "asset",
    "scene_sha256",
    "vertex_index_0_based",
    "scene_x_m",
    "scene_y_m",
    "scene_z_m",
    "local_x_m",
    "local_y_m",
    "local_z_m",
    "original_mesh",
    "original_triangle_0_based",
    "original_gap_m",
    "candidate_mesh",
    "candidate_triangle_0_based",
    "candidate_gap_m",
    "change_m",
    "status",
]


class Witness:
    def __init__(self, sets):
        self.names = list(sets)
        self.starts = np.r_[0, np.cumsum([len(v) for v in sets.values()])]
        self.t = np.concatenate(list(sets.values()))
        self.low, self.high = self.t.min(1), self.t.max(1)
        self.near = cKDTree(self.t.reshape(-1, 3))

    def at(self, p):
        radius, _ = self.near.query(p)
        keep = np.flatnonzero(((self.low <= p + radius + 1.0e-7) & (self.high >= p - radius - 1.0e-7)).all(1))
        require(len(keep) > 0, "No triangular surface near placement")
        q = closest_point(self.t[keep], np.broadcast_to(p, (len(keep), 3)))
        d = np.linalg.norm(q - p, axis=1)
        k = d.argmin()
        face = keep[k]
        index = np.searchsorted(self.starts, face, side="right") - 1
        return [self.names[index], int(face - self.starts[index]), float(d[k])]


def record(evidence, ready, groups, build):
    from assemblies import turn

    rows = []
    manifest = parse((evidence / "inputs.json").read_bytes())
    hashes = parse((evidence / "scene-points" / "checksums.json").read_bytes())
    for key, group in groups.items():
        for name, member in group["members"].items():
            ids = member.get("residual_indices", [])
            require(len(ids) == member["points"] - member["surface_matched"], "Missing residual indices")
            if not ids:
                continue
            base, edit = {}, {}
            model = build["families"][name]
            for stem, info in model["meshes"].items():
                if "_LOD" in stem:
                    continue
                path = check_name(model["directory"] + "/" + stem + ".fbx")
                origin = manifest["changes"].get(path, {}).get("folder", "reference")
                require(origin in ("reference", "separated"), "Source category")
                for target, root, h in (
                    (base, evidence / origin, manifest["expected"][path]),
                    (edit, ready, info["output_sha256"]),
                ):
                    data = (root / path).read_bytes()
                    require(sha(data) == h, "Assembly input changed")
                    mesh = read_mesh(data)
                    target[stem] = mesh.position[mesh.indices[mesh.triangles()]]
            source = group["sha256"]
            file = evidence / "scene-points" / (source + ".npz")
            require(sha(file.read_bytes()) == hashes[source], "Different scene coordinates")
            with np.load(file, allow_pickle=False) as values:
                xyz = values[name]
            require(sha(xyz.tobytes()) == member["coordinates_sha256"], "Coordinate order changed")
            local = (xyz[ids] - member["offset_m"]) @ turn(member["quarter_turns"]).T
            before, after = Witness(base), Witness(edit)
            for idx, p in zip(ids, local):
                first, last = before.at(p), after.at(p)
                gap = last[-1]
                change = gap - first[-1]
                require(
                    0.001 - 1e-9 <= gap <= member["surface_gap_bound_m"] + 1.0e-7, "Inconsistent assembly gap"
                )
                status = "preexisting" if first[-1] >= 0.001 and abs(change) <= 0.00001 else "inspect"
                rows.append(
                    [key, name, source, idx, *xyz[idx].tolist(), *p.tolist(), *first, *last, change, status]
                )
    require(all(len(row) == len(COLUMNS) for row in rows), "Residual CSV shape")
    return rows


def contextualize(evidence, ready, book, build):
    """Identify geometric witnesses without changing the source residual ledger."""
    from assemblies import turn
    from surfaces import normal
    from support import trace, front_support
    from scipy.stats import qmc

    manifest = parse((evidence / "inputs.json").read_bytes())

    def read(name, suffix, prior):
        model = build["families"][name]
        stem = name + suffix
        path = check_name(model["directory"] + "/" + stem + ".fbx")
        if prior:
            folder = manifest["changes"].get(path, {}).get("folder", "reference")
            require(folder in ("reference", "separated"), "Source category")
            root, h = evidence / folder, manifest["expected"][path]
        else:
            root, h = ready, model["meshes"][stem]["output_sha256"]
        data = (root / path).read_bytes()
        require(sha(data) == h, "Assembly changed " + stem)
        return read_mesh(data)

    result = {}
    rows = book["residuals"]
    require(len(rows) == 28 and all(r[-1] == "preexisting" for r in rows), "Reassess assembly residuals")
    for key, source, target, count in [
        ("Harper", "ClassicsBuilding", "WieboldtHall", 24),
        ("CampusNorth", "CampusNorthResidential", "CampusNorthResidential", 4),
    ]:
        rec = book["groups"][key]["members"][target]
        hits = [r for r in rows if r[0] == key and r[1] == source]
        require(len(hits) == count, "Different placement residuals " + key)
        points = (np.asarray([row[4:7] for row in hits]) - rec["offset_m"]) @ turn(rec["quarter_turns"]).T
        info = dict(source=source, witness=target, indices=[r[3] for r in hits])
        result[key] = info
        for label, prior in [("original", True), ("candidate", False)]:
            body = read(target, "", prior)
            if key == "Harper":
                w = Witness({target: body.position[body.indices[body.triangles()]]})
                matches = [w.at(p) for p in points]
                gap = max(v[2] for v in matches)
                require(gap < 1.0e-5, "Lost adjacent building witness")
                info[label] = dict(
                    max_gap_m=gap, faces=[v[1] for v in matches], gaps_m=[v[2] for v in matches]
                )
                continue
            pane = read(target, "_Win", prior)
            all_faces = pane.position[pane.indices[pane.triangles()]]
            distances, closest = cKDTree(points).query(all_faces)
            sel = np.flatnonzero((distances < 0.08).all(1))
            require(len(sel) == 2 and set(closest[sel].ravel()) == set(range(4)), "Changed window outline")
            t = all_faces[sel]
            axis = normal(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]))
            delta = t - points[closest[sel]]
            along = np.sum(delta * axis[:, None, :], axis=-1)
            cross = float(np.max(np.linalg.norm(delta - along[:, :, None] * axis[:, None, :], axis=-1)))
            require(cross < 1.0e-5 and np.max(np.abs(along - 0.0365)) < 1.0e-5, "Window projection changed")
            uv = qmc.Sobol(2, seed=9917).random_base2(10)
            flip = uv.sum(1) > 1
            uv[flip] = 1.0 - uv[flip]
            origins = (np.column_stack((uv, 1 - uv.sum(1))) @ t).reshape(-1, 3)
            rays = -np.repeat(axis, len(uv), axis=0)
            first = trace(body, origins, rays)
            valid = front_support(body, origins, rays, first)
            require(
                valid.hit.all() and valid.facing.all() and np.max(abs(valid.distance - 0.004)) < 1.0e-5,
                "No close front-facing backing",
            )
            info[label] = dict(
                faces=sel.tolist(),
                offset_min_m=float(along.min()),
                offset_max_m=float(along.max()),
                worst_transverse_m=cross,
                first=first.summary(),
                front_support=valid.summary(),
            )
    return result
