"""Verify rectilinear openings and projected alpha cutouts in a dedicated chart.

Images are addressed from the lower left. Only the four *outer* UV edges may be
fractional. All openings fall on texel boundaries and are checked against the
actual output PNG before being expanded for orthographic QA and window rays.
"""

from dataclasses import dataclass, replace
import numpy as np
from pack import require


@dataclass(frozen=True)
class Panel:
    left: float
    bottom: float
    right: float
    top: float
    holes: tuple
    transpose: bool = False
    pixels: bytes = b""
    size: int = 1024

    def uv(self, left=None, bottom=None, right=None, top=None):
        x, y, r, t = [s if v is None else v for v, s in zip((left, bottom, right, top), self.extent())]
        q = np.array([[x, y], [r, y], [r, t], [x, t]], float)
        return (q[:, ::-1] if self.transpose else q) / self.size

    def extent(self):
        return self.left, self.bottom, self.right, self.top

    def region(self):
        return (
            int(np.floor(self.left)),
            int(np.floor(self.bottom)),
            int(np.ceil(self.right)),
            int(np.ceil(self.top)),
        )

    def alpha(self):
        left, bottom, right, top = self.region()
        if self.pixels:
            require(
                not self.holes and len(self.pixels) == (top - bottom) * (right - left), "Bad projected mask"
            )
            return np.frombuffer(self.pixels, np.uint8).reshape(top - bottom, right - left)
        layer = np.full((top - bottom, right - left), 255, np.uint8)
        for x, y, u, v in self.holes:
            require(self.left < x < u < self.right and self.bottom < y < v < self.top, "Window beyond frame")
            layer[y - bottom : v - bottom, x - left : u - left] = 0
        return layer

    def validate(self, image):
        left, bottom, right, top = self.region()
        alpha = image[::-1].T if self.transpose else image[::-1]
        part = alpha[bottom:top, left:right]
        require(np.array_equal(part, self.alpha()), "Different alpha boundaries")
        # Expand identical runs of opaque texels, keeping exact fractional outer edges.
        breaks = np.r_[0, np.flatnonzero(np.any(np.diff(part, axis=0), axis=1)) + 1, top - bottom]
        for y, v in zip(breaks, breaks[1:]):
            cuts = np.flatnonzero(np.diff(np.r_[False, part[y] >= 128, False])).reshape(-1, 2)
            for x, u in cuts:
                yield (
                    max(left + x, self.left),
                    max(bottom + y, self.bottom),
                    min(left + u, self.right),
                    min(bottom + v, self.top),
                )


def expand(mesh, image, panels):
    """Validate the physical UVs, winding and chart count before clipping."""
    if not panels:
        return mesh
    require(
        image.size in ((512, 512), (1024, 1024), (2048, 2048))
        and image.mode == "RGBA"
        and all(panel.size == image.width for panel in panels),
        "Wrong alpha chart size or mode",
    )
    alpha = np.asarray(image.getchannel("A"))
    uv = mesh.uv.reshape(-1, 3, 2)
    points = mesh.position[mesh.indices.reshape(-1, 3)]
    norm = mesh.normal.reshape(-1, 3, 3)
    retained = np.ones(len(points), bool)
    parts = []
    for panel, count in panels.items():
        corners = panel.uv()
        inside = ((uv >= corners.min(0) - 1e-6) & (uv <= corners.max(0) + 1e-6)).all((1, 2))
        ids = np.flatnonzero(inside)
        require(
            len(ids) == 2 * count and np.all(ids[1::2] == ids[::2] + 1) and retained[ids].all(),
            "Missing, unpaired or duplicate panels",
        )
        retained[ids] = False
        patches = list(panel.validate(alpha))
        for i, j in ids.reshape(-1, 2):
            chart = uv[i : j + 1].reshape(6, 2)
            xyz = points[i : j + 1].reshape(6, 3)
            distance = np.linalg.norm(corners[:, None] - chart[None, :], axis=2)
            require(max(distance.min(0).max(), distance.min(1).max()) < 1.0e-6, "Nonrectangular panel")
            a, b, c, d = xyz[np.argmin(distance, axis=1)]
            normal = np.cross(b - a, d - a)
            require(
                np.allclose(c - b, d - a, atol=0.00005, rtol=0) and np.linalg.norm(normal) > 1e-6,
                "Non-affine cutout",
            )
            sign = np.cross(xyz[1] - xyz[0], xyz[2] - xyz[0]) @ normal
            require(
                abs(sign) > 1.0e-12 and np.all(norm[i : j + 1] @ normal * np.sign(sign) > 0), "Panel winding"
            )
            for bounds in patches:
                rect = panel.uv(*bounds)
                coords = (rect - corners[0]) @ np.linalg.inv(corners[[1, 3]] - corners[0])
                surface = a + coords @ np.vstack([b - a, d - a])
                for f in ([0, 1, 2], [0, 2, 3]):
                    if sign < 0:
                        f = f[::-1]
                    parts.append((surface[f], rect[f], norm[i]))
    pos, tex, n = zip(*parts)
    vectors = np.concatenate([points[retained], pos]).reshape(-1, 3)
    mapping = np.concatenate([uv[retained], tex]).reshape(-1, 2)
    normals = np.concatenate([norm[retained], n]).reshape(-1, 3)
    return replace(
        mesh,
        position=vectors,
        indices=np.arange(len(vectors), dtype=np.int32),
        normal=normals,
        uv=mapping,
        sizes=np.full(len(vectors) // 3, 3, dtype=np.int32),
    )


def keller(mesh, image):
    """The source stores roof grate quad halves in separate polygon runs.

    Pair them only in the inspection mesh. The export keeps all original
    UVs, normals and topology, including the top and underside of the grate.
    """
    # The second reviewed export drops four fully occluded, opaque
    # triangles outside the grate. Each grate half retains all its UVs.
    layouts = {
        "d0806de2900399e100f0fe5460df62543760889b1ec6c2940cc2f821ff761d71": (
            [4338, 4339, 4744, 4745, 5150, 5151, 5346, 5347],
            [11127, 11128, 11533, 11534, 11939, 11940, 12135, 12136],
        ),
        "49f70bc5ef60d53e50dd846d147eca4242a7dad83a93a547c6cebf83941672ba": (
            [4336, 4337, 4742, 4743, 5148, 5149, 5344, 5345],
            [11123, 11124, 11529, 11530, 11935, 11936, 12131, 12132],
        ),
    }
    fingerprint = mesh.fingerprint()
    require(fingerprint in layouts, "Different Keller Center roof")
    left, right = layouts[fingerprint]
    a = np.asarray(image.getchannel("A"))[::-1]
    require(a.shape == (2048, 2048) and (a < 128).sum() == 94088, "Unrecognized Keller alpha")
    indices = np.column_stack((left, right)).ravel()
    rest = np.ones(len(mesh.sizes), bool)
    rest[indices] = False
    permutation = np.r_[np.flatnonzero(rest), indices]
    corners = (permutation[:, None] * 3 + np.arange(3)).ravel()
    inspection = replace(
        mesh, indices=mesh.indices[corners], normal=mesh.normal[corners], uv=mesh.uv[corners]
    )
    panels = {}
    for i in (left[0], left[4]):
        tri = mesh.uv.reshape(-1, 3, 2)[i] * 2048
        box = Panel(*tri.min(0), *tri.max(0), (), size=2048)
        x, y, u, v = box.region()
        panels[replace(box, pixels=a[y:v, x:u].tobytes())] = 4
    return expand(inspection, image, panels)
