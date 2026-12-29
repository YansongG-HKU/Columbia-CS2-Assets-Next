"""Resolve coincident opaque finishes by partitioning their common plane.

All dimensions are in metres. Cut lower-priority surfaces only. Opposing
faces, alpha openings and non-coplanar intersections are never occluders.
The operation stays in the parent's chart and carries its corner attributes.
"""

from dataclasses import dataclass

import numpy as np
import shapely

from geometry import area_uv, read_mesh, measure
from coincidence import overlap_distance
from depth_check import SEPARATION
from pack import require, sha
from static_fbx import encode_fbx, parse_fbx
from surfaces import DATA, attribute, normal, streams, topology, direct, remap_attributes
from retopology import verify_corners


class PrecisionError(ValueError):
    """A proposed cut requires unsafe extrapolation or invisible sliver triangles."""


def check(ok, reason):
    if not ok:
        raise PrecisionError(reason)


@dataclass
class Partition:
    parents: np.ndarray
    above: np.ndarray
    vertices: np.ndarray
    corners: dict
    removed: float
    error: float
    distance: float

    @property
    def cost(self):
        return len(self.vertices) - len(self.parents)


def signed(a):
    u = a[:, 1] - a[:, 0]
    v = a[:, 2] - a[:, 0]
    return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]


def layer_weights(xy, points):
    axes = xy[1:] - xy[:1]
    partial = (points - xy[0]) @ np.linalg.inv(axes)
    return np.concatenate((1.0 - partial.sum(-1, keepdims=True), partial), axis=-1)


def compatible(xy, world, charts, smoothing, quantized=False):
    """Merge halves of a panel only with a common affine UV map and frame."""
    # Some authored two-triangle UV rectangles were independently rounded
    # by the exporter. Allow at most 1/1024 texel even at 4K, with no
    # relaxation of the world-space plane or shared smoothing requirement.
    uv_limit = 2.0**-22 if quantized else 1.0e-8
    frame_limit = 8.0e-6 if quantized else 1.0e-6
    if len(xy) == 1:
        return True
    if np.ptp(smoothing):
        return False
    weights = layer_weights(xy[0], xy)
    if np.abs(weights @ world[0] - world).max() > 1.0e-8:
        return False
    for k, v in charts.items():
        if k == "UV":
            if np.abs(weights @ v[0] - v).max() > uv_limit:
                return False
        elif np.abs(v - v[0, 0]).max() > frame_limit:
            return False
    return True


def triangulate(region):
    if region.is_empty:
        return np.empty((0, 3, 2))
    # Drop numerically collinear vertices, including the old quad diagonal.
    simple = shapely.simplify(region, 1.0e-8, preserve_topology=True)
    triangles = shapely.get_parts(shapely.constrained_delaunay_triangles(simple))
    if not len(triangles):
        return np.empty((0, 3, 2))
    return shapely.get_coordinates(triangles).reshape(-1, 4, 2)[:, :3]


def stabilize_uv(uv, locked):
    """Avoid rounding a newly cut corner onto the opposite edge in float32.

    Search just the adjacent representable values. Original corners stay
    locked, the UV winding is preserved and no texel-scale moves are allowed.
    """
    a = area_uv(uv)
    rounded = uv.astype(np.float32)
    b = area_uv(rounded.astype(float))
    for i in np.flatnonzero((np.abs(a) > 1.0e-14) & ((a * b <= 0) | (np.abs(b) <= 1.0e-14))):
        best = None
        for corner in np.flatnonzero(~locked[i]):
            for axis in (0, 1):
                for end in (0.0, 1.0):
                    old = uv[i, corner, axis]
                    value = float(np.nextafter(rounded[i, corner, axis], np.float32(end)))
                    if not 0.0 <= value <= 1.0 or abs(value - old) > 9.0e-8:
                        continue
                    test = uv[i : i + 1].copy()
                    test[0, corner, axis] = value
                    areas = np.array([area_uv(x)[0] for x in (test, test.astype(np.float32).astype(float))])
                    if np.all(areas * np.sign(a[i]) > 1.0e-14):
                        score = (np.max(abs(areas - a[i])), abs(value - old), int(corner), axis, value)
                        if best is None or score < best:
                            best = score
        if best is not None:
            _, _, c, k, v = best
            uv[i, c, k] = v


def stable_fragments(local, world):
    """Check both importer-local and transformed single-precision triangles.

    A tiny sliver can round onto its own edge before the object transform.
    Blender then loses normal information, including at shared corners.
    Only new cut fragments are eligible, with coverage tested after removal.
    """
    keep = np.ones(len(local), bool)
    for xyz in (local, world):
        for dtype in (np.float64, np.float32):
            x = xyz.astype(dtype).astype(float)
            longest = np.linalg.norm(x - np.roll(x, 1, axis=1), axis=2).max(axis=1)
            area2 = np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1)
            keep &= (longest > 0) & (area2 >= 2.1e-6 * longest)
    return keep


class Body:
    def __init__(self, binary, mesh):
        self.stabilize = False
        self.trim_fragments = False
        self.quantized = False
        self.digest = sha(binary)
        doc, _ = parse_fbx(binary)
        self.geo = geo = doc.one("Objects").one("Geometry")
        self.local, self.tri = streams(geo)
        require(np.array_equal(self.tri.ravel(), mesh.indices) and (mesh.sizes == 3).all(), "Topology drift")
        self.world = mesh.position[self.tri]
        c = np.cross(self.world[:, 1] - self.world[:, 0], self.world[:, 2] - self.world[:, 0])
        self.normal = normal(c)
        self.area = np.linalg.norm(c, axis=1) / 2
        self.charts = {
            k: attribute(geo, k, *DATA[k]).reshape(len(self.tri), 3, -1)
            for k in DATA
            if geo.all("LayerElement" + k)
        }
        require(set(self.charts) >= {"Normal", "UV"}, "Missing per-corner data")
        self.smoothing = (
            geo.one("LayerElementSmoothing").one("Smoothing").array().ravel()
            if geo.all("LayerElementSmoothing")
            else np.zeros(len(self.tri), int)
        )
        require(len(self.smoothing) == len(self.tri), "Mixed smoothing")
        if geo.all("LayerElementMaterial"):
            require(
                geo.one("LayerElementMaterial").one("MappingInformationType").get() == "AllSame",
                "Expected a single material",
            )
        self.mesh = mesh

    def cut(self, parents, above, group=True):
        parents = np.asarray(parents, dtype=int)
        above = np.asarray(above, dtype=int)
        require(
            len(parents) > 0 and len(above) > 0 and not np.intersect1d(parents, above).size, "Self clipping"
        )
        return self._partition(parents, above, self.world[above], self.normal[above], group)

    def adjacent(self, parents, foreign):
        """Trim only against a separately verified adjacent opaque surface in this frame."""
        parents = np.asarray(parents, dtype=int)
        xyz = np.asarray(foreign, dtype=float)
        require(
            parents.ndim == 1
            and len(parents) > 0
            and len(set(parents)) == len(parents)
            and parents.min() >= 0
            and parents.max() < len(self.tri),
            "Invalid local joint faces",
        )
        require(
            xyz.ndim == 3 and xyz.shape[1:] == (3, 3) and len(xyz) > 0 and np.isfinite(xyz).all(),
            "Invalid adjacent faces",
        )
        vectors = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
        require((np.linalg.norm(vectors, axis=1) > 1.0e-12).all(), "Degenerate adjacent faces")
        return self._partition(parents, np.empty(0, dtype=int), xyz, normal(vectors), True)

    def _partition(self, parents, above, xyz, other_normal, group):
        world = self.world[parents]
        first = parents[0]
        n = self.normal[first]
        flat = np.delete(np.arange(3), np.abs(n).argmax())
        check(np.min(other_normal @ n) > 1.0 - 1.0e-8, "Noncoplanar")
        xy = world[:, :, flat]
        charts = {k: a[parents] for k, a in self.charts.items()}
        check(
            len(parents) == 1
            or (group and compatible(xy, world, charts, self.smoothing[parents], self.quantized)),
            "Different affine mapping",
        )
        lower = shapely.union_all(shapely.polygons(xy))
        check(abs(lower.area - np.abs(signed(xy)).sum() * 0.5) < 1.0e-8, "Source self-overlap")
        covers = shapely.polygons(xyz[:, :, flat])
        overlap = shapely.intersection(lower, covers)
        corners, index = shapely.get_coordinates(overlap, return_index=True)
        distance = float(
            overlap_distance(
                corners,
                np.broadcast_to(world[0, 0], (len(corners), 3)),
                xyz[index, 0],
                np.broadcast_to(n, (len(corners), 3)),
                other_normal[index],
                np.abs(n).argmax(),
            ).max(initial=0.0)
        )
        check(distance <= SEPARATION + 1.0e-10, "Separated planes")
        higher = shapely.union_all(covers)
        left = shapely.difference(lower, higher)
        pieces = triangulate(left)
        # Correct winding before applying the original per-corner map.
        switch = signed(pieces) * signed(xy[:1])[0] < 0
        pieces[switch] = pieces[switch, ::-1]
        weights = layer_weights(xy[0], pieces)
        vertices = weights @ self.local[self.tri[first]]
        data = {k: weights @ a[0] for k, a in charts.items()}
        world_new = weights @ world[0]
        if len(pieces):
            # Preserve all original vertices of the patch exactly.
            delta = np.linalg.norm(pieces.reshape(-1, 1, 2) - xy.reshape(1, -1, 2), axis=2)
            pick = np.argmin(delta, axis=1)
            hit = delta[np.arange(len(pick)), pick] <= 1.0e-10
            for out, old in [(vertices, self.local[self.tri[parents]]), (world_new, world)] + [
                (data[k], a) for k, a in charts.items()
            ]:
                out.reshape(-1, out.shape[-1])[hit] = old.reshape(-1, out.shape[-1])[pick[hit]]
            # Reject slivers that collapse after conversion to the game vertex precision.
            uv = data["UV"]
            if self.stabilize:
                stabilize_uv(uv, hit.reshape(-1, 3))
            valid = np.ones(len(uv), bool)
            for dtype in (np.float64, np.float32):
                points = world_new.astype(dtype).astype(float)
                cross = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
                valid &= ((cross @ n) > 2.0e-12) & (np.abs(area_uv(uv.astype(dtype).astype(float))) > 1.0e-14)
            if self.trim_fragments:
                valid &= stable_fragments(vertices, world_new)
            data = {k: v[valid] for k, v in data.items()}
            vertices = vertices[valid]
            world_new = world_new[valid]
            for k in ("Normal", "Tangent", "Binormal"):
                if k in data and len(vertices):
                    check(np.linalg.norm(data[k], axis=-1).min() > 1.0e-6, "Degenerate frame")
                    data[k] = normal(data[k])
            if len(vertices):
                check(data["UV"].min() >= -1e-7 and data["UV"].max() <= 1.0000001, "Chart extrapolation")
        # Bound the actual difference, counting pinholes, overshoot and duplicates independently.
        projected = world_new[:, :, flat]
        covered = shapely.union_all(shapely.polygons(projected))
        error = shapely.symmetric_difference(left, covered).area
        duplicate = abs(np.abs(signed(projected)).sum() * 0.5 - covered.area)
        scale = np.max(np.abs(n))
        error = (error + duplicate) / scale
        check(error < 1.0e-5 and duplicate / scale < 1.0e-9, "Incomplete coverage")
        if error > 1.0e-9:
            # Some FBX exports repeat a common edge with a few micrometres
            # of float noise. Bound the *width* as well as the missing area.
            band = 3.0e-6 * scale
            both = shapely.union(covered, higher)
            # GEOS covers(A, EMPTY) is false. When a whole fragment was
            # absorbed, test the original against the cover as usual, but
            # there are no surviving vertices to test for overshoot.
            check(
                shapely.covers(shapely.buffer(both, band), lower)
                and (covered.is_empty or shapely.covers(shapely.buffer(lower, band), covered)),
                "Visible edge displacement",
            )
        removed = (lower.area - left.area) / scale
        check(removed > 1.0e-10, "No intersection")
        return Partition(parents, above, vertices, data, float(removed), float(error), distance)

    def write(self, raw, name, parts, extra=()):
        """Copy surviving faces in order. Share new control points only inside their parent patch."""
        require(parts and sha(raw) == self.digest, "Empty or missing replacement")
        geo_doc, _ = parse_fbx(raw)
        geo = geo_doc.one("Objects").one("Geometry")
        keep = np.ones(len(self.tri), bool)
        changes = []
        for part in parts:
            require(keep[part.parents].all(), "Conflicting patch")
            keep[part.parents] = False
            if len(part.vertices):
                changes.append(part)
        extra = np.asarray(extra, dtype=int)
        require(keep[extra].all() and np.unique(extra).size == len(extra), "Unexpected hidden face")
        keep[extra] = False
        used, inv = np.unique(self.tri[keep], return_inverse=True)
        indices = [inv.reshape(-1, 3)]
        points = [self.local[used]]
        remap = np.full(len(self.local), -1, dtype=int)
        remap[used] = np.arange(len(used))
        offset = len(used)
        for part in changes:
            # Keep points at existing control points attached to their original neighbours.
            vertex, rev = np.unique(part.vertices.reshape(-1, 3), axis=0, return_inverse=True)
            old = np.unique(self.tri[part.parents])
            equal = (vertex[:, None, :] == self.local[old][None, :, :]).all(-1)
            matched = equal.sum(1) == 1
            index = old[equal.argmax(1)]
            ids = np.where(matched, remap[index], -1)
            new = ids < 0
            ids[new] = np.arange(offset, offset + new.sum())
            remap[index[matched]] = ids[matched]
            points.append(vertex[new])
            indices.append(ids[rev].reshape(-1, 3))
            offset += int(new.sum())
        # Validate supported layers on the original mesh before replacing the streams.
        remap_attributes(geo, keep, keep.repeat(3))
        topology(geo, np.concatenate(points), np.concatenate(indices))
        if changes:
            for k, a in self.charts.items():
                direct(geo, k, DATA[k][0], np.concatenate([a[keep]] + [p.corners[k] for p in changes]))
            if geo.all("LayerElementSmoothing"):
                layer = geo.one("LayerElementSmoothing").one("Smoothing")
                layer.put(
                    np.concatenate(
                        [self.smoothing[keep]]
                        + [np.full(len(p.vertices), self.smoothing[p.parents[0]]) for p in changes]
                    )
                )
        result = encode_fbx(geo_doc)
        candidate = read_mesh(result)
        verify_corners(self.mesh, candidate, keep)
        profile = measure(candidate, name)
        require(not profile["flags"], name + " invalid cut " + str(profile["flags"]))
        require(profile["triangles"] == len(keep) + sum(p.cost for p in parts) - len(extra), "Cost mismatch")
        require(sum(p.error for p in parts) < 1.0e-4, "Coverage difference exceeds 1 cm²")
        return (
            result,
            candidate,
            profile,
            dict(
                modified=int((~keep).sum()) - len(extra),
                inserted=sum(len(p.vertices) for p in changes),
                removed_overlap_m2=sum(p.removed for p in parts),
                symmetric_error_m2=sum(p.error for p in parts),
                largest_separation_m=max(p.distance for p in parts),
                hidden_removed=int(len(extra)),
            ),
        )
