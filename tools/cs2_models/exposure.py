"""Check window foreground, untextured surface UVs and water / lawn support.

The front test covers the first half metre, without glazing, props, adjacent
buildings, lighting or texture filtering. A sample can hit an intentional
sill, mullion or roof overhang. Visibility is never inferred from ray count
alone. An independent Blender run checks the actual float32 UV values.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import shapely
from PIL import Image

from assessment import room_registration
from cutouts import displayed
from coincidence import room_precision, sheet_contact
from geometry import read_mesh, overlap_faces
from pack import parse, require, sha
from scope import validate_scope
from sheet_uv import profile
from support import trace, points, front_support, DENSE
from surfaces import normal


def front(mesh, o, d, span=0.5):
    """Distance in front of the pane to the first outward-facing obstruction."""
    start = o - span * d
    first = trace(mesh, start, d)
    hit = front_support(mesh, start, d, first)
    return span - hit.distance


def area_checks(main, candidate, window):
    """Estimate projected window coverage for rebuilt relief.

    Integrate per triangle instead of treating tiny fragments as whole
    windows. Fit and verification have different sample sets. Sample count
    is fixed for reproducibility. Units are square metres on pane surfaces.
    """
    from scipy.stats import qmc

    uv = qmc.Sobol(2, seed=7).random_base2(9)
    flip = uv.sum(1) > 1
    uv[flip] = 1.0 - uv[flip]
    weights = np.column_stack((1 - uv.sum(1), uv))
    q = window.position[window.indices.reshape(-1, 3)]
    vectors = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    area = np.linalg.norm(vectors, axis=1) * 0.5
    o = (weights @ q).reshape(-1, 3)
    d = -np.repeat(normal(vectors), len(uv), axis=0)
    a = front(main, o, d) > 0.0001
    b = front(candidate, o, d) > 0.0001
    delta = b & ~a

    def measure(mask):
        return round(float(mask.reshape(-1, len(uv)).mean(1) @ area), 6)

    return dict(
        samples_per_triangle=len(uv),
        sample_count=len(o),
        window_area_m2=float(area.sum()),
        main_m2=measure(a),
        far_m2=measure(b),
        both_m2=measure(a & b),
        additional_m2=measure(delta),
        newly_fully_covered_faces=int(delta.reshape(-1, len(uv)).all(1).sum()),
    )


class Foreground:
    """Cast parallel groups of pane rays against nearby front sides in float64.

    Index horizontal bounds once. Each parallel bundle has an exact swept
    bounding box. Apply the same per-triangle intersection test as the
    precision fallback in support.py, without rebuilding a BVH per normal.
    """

    def __init__(self, mesh):
        self.xyz = mesh.position[mesh.indices.reshape(-1, 3)]
        self.lower = self.xyz.min(1)
        self.upper = self.xyz.max(1)
        self.index = shapely.STRtree(self.footprints(self.lower, self.upper))
        self.normal = normal(np.cross(self.xyz[:, 1] - self.xyz[:, 0], self.xyz[:, 2] - self.xyz[:, 0]))

    @staticmethod
    def footprints(lower, upper):
        return shapely.box(lower[:, 0], lower[:, 2], upper[:, 0], upper[:, 2])

    def query(self, o, d, span=0.5):
        from support import closest_pair

        stride = len(DENSE)
        if len(o) > 1024 * stride:
            batch = 1024 * stride
            return np.concatenate(
                [self.query(o[i : i + batch], d[i : i + batch], span) for i in range(0, len(o), batch)]
            )
        start = o - span * d
        lo = np.minimum(start, o).reshape(-1, stride, 3).min(1) - 1.0e-7
        hi = np.maximum(start, o).reshape(-1, stride, 3).max(1) + 1.0e-7
        rays = d[::stride]
        require(np.array_equal(d, rays.repeat(stride, 0)), "Different directions inside a pane bundle")
        owner, idx = self.index.query(self.footprints(lo, hi))
        facing = np.einsum("ij,ij->i", self.normal[idx], rays[owner]) < -1.0e-9
        mask = facing & (self.lower[idx, 1] <= hi[owner, 1]) & (self.upper[idx, 1] >= lo[owner, 1])
        inds = idx[mask]
        groups = owner[mask]
        if (np.diff(groups) < 0).any():
            order = np.argsort(groups, kind="stable")
            groups, inds = groups[order], inds[order]
        ends = np.cumsum(np.bincount(groups, minlength=len(lo)))
        rows = np.arange(stride)
        result = np.full((len(lo), stride), -np.inf)
        origins = start.reshape(-1, stride, 3)
        direct = d.reshape(-1, stride, 3)
        for n in np.flatnonzero(np.diff(ends, prepend=0)):
            ids = inds[ends[n - 1] if n else 0 : ends[n]]
            _, distance, _ = closest_pair(self.xyz[ids], np.ones(len(ids), bool), origins[n], direct[n], rows)
            result[n] = span - distance[0]
        return result.ravel()


AZIMUTHS = (0, -35, 35, -65, 65, -80, 80, -15, 15, -50, 50)
ELEVATIONS = (0, 30, 60, 15, 45, 75, 85)


def exterior_witnesses(body, win, ids, azimuths=AZIMUTHS, elevations=ELEVATIONS):
    """Find a clear path from the window to open space in the upper hemisphere.

    A hit on either side disqualifies a proposed path. A positive observation
    is independently tested in float64 over every triangle. No observation
    cannot establish invisibility.
    """
    from embreex import rtcore_scene
    from embreex.mesh_construction import TriangleMesh
    from support import closest_pair

    if not len(ids):
        return {}
    o, d = points(win, True)
    ids = np.asarray(ids)
    v = -d.reshape(-1, len(DENSE), 3)[ids, 0]
    up = np.tile([0.0, 1.0, 0.0], (len(ids), 1))
    up[np.abs(v[:, 1]) > 0.95] = [0.0, 0.0, -1.0]
    right = normal(np.cross(up, v))
    vert = np.cross(v, right)
    origin = o.reshape(-1, len(DENSE), 3)[ids]
    shift = body.position.min(axis=0)
    scale = 100.0 / np.linalg.norm(np.ptp(body.position, axis=0))
    caster = rtcore_scene.EmbreeScene()
    ix = body.indices.reshape(-1, 3)
    TriangleMesh(
        scene=caster,
        vertices=np.ascontiguousarray((body.position - shift) * scale, np.float32),
        indices=np.ascontiguousarray(ix, np.int32),
    )
    tri = body.position[ix]
    mask = np.ones(len(ix), bool)
    confirmed = np.zeros(len(ids), bool)
    witnesses = {}
    for az in azimuths:
        for h in elevations:
            a, b = np.deg2rad([az, h])
            rays = (v * np.cos(a) + right * np.sin(a)) * np.cos(b) + vert * np.sin(b)
            todo = np.flatnonzero(~confirmed & (rays[:, 1] >= -1e-8))
            if not len(todo):
                continue
            batch = rays[todo].repeat(len(DENSE), 0)
            x = origin[todo].reshape(-1, 3)
            hit = caster.run(
                np.ascontiguousarray((x - shift) * scale, np.float32), np.ascontiguousarray(batch, np.float32)
            )
            cand = hit.reshape(-1, len(DENSE)) < 0
            sel = np.flatnonzero(cand.any(1))
            if not len(sel):
                continue
            test = np.argmax(cand[sel], axis=1)
            idx = sel * len(DENSE) + test
            exact = closest_pair(tri, mask, x, batch, idx)[0][0] < 0
            passed = todo[sel[exact]]
            confirmed[passed] = True
            for i, sample in zip(passed, test[exact]):
                witnesses[str(ids[i])] = [int(sample), az, h]
        if confirmed.all():
            break
    return witnesses


def outlook(body, window):
    o, d = points(window, True)
    foreground = Foreground(body)
    depth = foreground.query(o, d)
    mask = depth > 0.0001
    covered = mask.reshape(-1, len(DENSE)).all(1)
    tri = window.position[window.indices.reshape(-1, 3)]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) * 0.5
    observed = np.zeros(len(area), bool)
    if covered.any():
        # Search both sides of the pane normal and elevated viewpoints for
        # an alternate line of sight. Restrict this to frontal candidates.
        ids = np.flatnonzero(covered)
        v = -d.reshape(-1, len(DENSE), 3)[ids, 0]
        up = np.tile([0.0, 1.0, 0.0], (len(ids), 1))
        up[np.abs(v[:, 1]) > 0.95] = [0.0, 0.0, -1.0]
        right = normal(np.cross(up, v))
        vertical = np.cross(v, right)
        start = o.reshape(-1, len(DENSE), 3)[ids]
        for a, h in [
            (0, 35),
            (-40, 0),
            (40, 0),
            (-40, 35),
            (40, 35),
            (0, 65),
            (-68, 0),
            (68, 0),
            (-65, 45),
            (65, 45),
        ]:
            active = ~observed[ids]
            if not active.any():
                break
            az, el = np.deg2rad([a, h])
            out = (v * np.cos(az) + right * np.sin(az)) * np.cos(el) + vertical * np.sin(el)
            ahead = foreground.query(start[active].reshape(-1, 3), -out[active].repeat(len(DENSE), 0))
            observed[ids[active]] = (ahead <= 0.0001).reshape(-1, len(DENSE)).any(1)
    blocked = covered & ~observed
    witnesses = exterior_witnesses(body, window, np.flatnonzero(covered))
    no_path = covered.copy()
    if witnesses:
        no_path[list(map(int, witnesses))] = False
    return dict(
        upper_witnesses=witnesses,
        no_upper_witness_faces=np.flatnonzero(no_path).tolist(),
        no_upper_witness_area_m2=round(float(area[no_path].sum()), 8),
        probes=len(o),
        frontal_intercepts=int(mask.sum()),
        near_50mm=int((mask & (depth < 0.05)).sum()),
        within_01mm=int((abs(depth) <= 0.0001).sum()),
        frontal_full_faces=int(covered.sum()),
        oblique_open_faces=int(observed.sum()),
        not_observed_faces=np.flatnonzero(blocked).tolist(),
        not_observed_m2=round(float(area[blocked].sum()), 8),
        window_m2=round(float(area.sum()), 6),
    )


def bed(body, layer):
    """Find the nearest retained floor, even where the underside of a rim intervenes."""
    origin, direction = points(layer, True)
    require(np.max(direction[:, 1]) < -0.999, "Expected horizontal grass or water")
    first = trace(body, origin, direction)
    supporting = front_support(body, origin, direction, first)
    require(supporting.hit.all() and supporting.facing.all(), "Unbacked water or lawn")
    rise = supporting.distance
    require(rise.min() > 0.0001 and rise.max() < 0.1, "Unreviewed grass or water clearance")
    overhead = trace(body, origin, -direction)
    t = body.position[body.indices.reshape(-1, 3)]
    q = layer.position[layer.indices.reshape(-1, 3)]
    normals = normal(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]))
    y = q[:, :, 1].mean(1).round(3)
    low = t[:, :, 1].min(1)
    high = t[:, :, 1].max(1)
    covered = total = miss = 0.0
    for stage in np.unique(y):
        f = (normals[:, 1] > 0.999) & (low >= stage - 0.1001) & (high < stage - 0.0001)
        footprint = shapely.union_all(shapely.polygons(q[y == stage][:, :, [0, 2]]))
        support = shapely.union_all(shapely.polygons(t[f][:, :, [0, 2]]))
        total += footprint.area
        covered += footprint.intersection(support).area
        miss += footprint.difference(support.buffer(0.0001)).area
    return dict(
        checked=len(origin),
        support_hits=int(supporting.hit.sum()),
        min_gap_m=float(rise.min()),
        max_gap_m=float(rise.max()),
        overhead_hits=int(overhead.hit.sum()),
        overhead_within_10cm=int((overhead.distance < 0.10).sum()),
        surface_m2=total,
        projected_gap_m2=max(0.0, total - covered),
        beyond_01mm_m2=float(miss),
    )


def audit(evidence, ready):
    data = parse((evidence / "build.json").read_bytes())
    validate_scope(evidence, data)
    records = {}
    for key, info in data["families"].items():
        src = ready / info["directory"]

        def get(n):
            raw = (src / (n + ".fbx")).read_bytes()
            require(sha(raw) == info["meshes"][n]["output_sha256"], "Stale mesh " + n)
            return read_mesh(raw)

        result = {}
        main_win = None
        for level in ("", "_LOD1", "_LOD2"):
            n = key + level
            body = None
            for suffix in ("_Gra", "_Wat", "_Gls", "_Win"):
                label = n + suffix
                if label not in info["meshes"]:
                    continue
                if body is None and suffix != "_Gls":
                    body = get(n)
                    tex = info["textures"][n + "_BaseColor.png"]
                    if tex["after"].get("clipped"):
                        path = ready / tex["path"]
                        require(sha(path.read_bytes()) == tex["output_sha256"], "Stale base color")
                        with Image.open(path) as im:
                            body = displayed(body, tex, im)
                mesh = get(label)
                if suffix == "_Win":
                    record = outlook(body, mesh)
                    record["precision"] = room_precision(mesh, label)
                    if level:
                        require(main_win is not None, "LOD without master windows")
                        record["room_fit"] = room_registration(main_win, mesh)
                    else:
                        main_win = mesh
                else:
                    xyz = mesh.position[mesh.indices.reshape(-1, 3)]
                    uv = mesh.uv.astype(np.float32).astype(np.float64).reshape(-1, 3, 2)
                    stats = profile(xyz, uv)
                    require(
                        stats["max_stretch"] is not None
                        and stats["max_stretch"] <= 1.01
                        and not overlap_faces(uv),
                        "Float32 UV distortion " + label,
                    )
                    record = dict(uv=stats)
                    if suffix in ("_Gra", "_Wat"):
                        record["floor"] = bed(body, mesh)
                        if suffix == "_Wat":
                            require(
                                record["floor"]["overhead_hits"] == 0 and n + "_Gls" not in info["meshes"],
                                "Glass enclosure or water cover requires inspection",
                            )
                record["contact"] = sheet_contact(mesh, label)
                result[label] = record
        records[key] = result
        print(
            key, len(result), sum(len(v.get("not_observed_faces", [])) for v in result.values()), flush=True
        )
    report = dict(
        revision=data["revision"], build_sha256=sha((evidence / "build.json").read_bytes()), families=records
    )
    (evidence / "exposure.json").write_text(
        json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("home", type=Path)
    p.add_argument("projects", nargs="+")
    args = p.parse_args()
    for project in args.projects:
        audit(args.home / project, args.home / "Ready" / project)
