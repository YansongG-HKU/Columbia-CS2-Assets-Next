"""Restore authored reveal depths on identifiable, displaced window fragments."""

import numpy as np
from assessment import room_registration
from exposure import outlook, exterior_witnesses
from geometry import read_mesh, measure
from pack import require, sha
from static_fbx import parse_fbx, encode_fbx
from support import points, trace
from surfaces import streams


CLAUDIA = "NA_ClaudiaCohenHall_7x5_LOD2_Win"


def cohen_reveal(stem, data, record, family_files):
    """Three pieces of the same lower sash slipped behind its LOD2 window backing.

    Reuse the depth of the upper row of that same pane. Leave the rendered
    mullion and pitched roof in front. Preserve the exact 25-room UV stream.
    """
    body_bytes = family_files[stem[:-4]]
    source_bytes = family_files[stem[:-9] + "_Win"]
    require(
        stem == CLAUDIA
        and sha(data) == "3fef844ba6a5f5b8a28731dd7dc9a736b1af7008cc1b29098e6121ff7c09bc4c"
        and sha(body_bytes) == "c1d41baaf9a0679eadf2abe83301d41ab34fe39634f9dbc57351be113aa25d38"
        and sha(source_bytes) == "311fc9a7631df89453471db35d916acbcf33cfa93adcbd646e1b5776675a1a7d",
        "Unreviewed dormer or window",
    )
    body = read_mesh(body_bytes)
    main = read_mesh(source_bytes)
    old = read_mesh(data)
    doc, _ = parse_fbx(data)
    geo = doc.one("Objects").one("Geometry")
    xyz, faces = streams(geo)
    xyz = xyz.copy()
    ids = np.array([150, 151, 159])
    vertices = np.unique(faces[ids])
    upper = xyz[faces[155], 1]
    require(
        np.array_equal(np.flatnonzero(np.isin(faces, vertices).any(1)), ids)
        and np.ptp(upper) < 1.0e-7
        and np.max(np.abs(upper[0] - xyz[vertices, 1] + 0.06)) < 1.0e-6,
        "Expected disjoint lower fragments and a 60 mm offset",
    )
    xyz[vertices, 1] = upper[0]
    geo.one("Vertices").put(xyz)
    out = encode_fbx(doc)
    new = read_mesh(out)
    require(
        np.array_equal(old.indices, new.indices)
        and np.array_equal(old.normal, new.normal)
        and np.array_equal(old.uv, new.uv)
        and np.allclose(
            new.position[vertices] - old.position[vertices], [0.0, 0.0, 0.06], atol=1.0e-6, rtol=0
        ),
        "Unexpected pane attribute drift",
    )
    mask = np.ones(len(new.position), bool)
    mask[vertices] = False
    require(np.array_equal(old.position[mask], new.position[mask]), "Unrelated pane displaced")
    registration = room_registration(main, new)
    require(
        not registration["unmatched"]
        and not registration["crossed_cells"]
        and registration["min_uv_coverage"] > 0.99999
        and registration["max_in_plane_m"] < 0.00001,
        "Different room geometry",
    )
    before = outlook(body, old)
    after = outlook(body, new)
    observations = exterior_witnesses(body, new, ids)
    require(
        before["no_upper_witness_faces"] == ids.tolist()
        and not after["no_upper_witness_faces"]
        and len(observations) == len(ids)
        and after["frontal_intercepts"] < before["frontal_intercepts"],
        "Dormer opening not restored",
    )
    origin, rays = points(new, True)
    nearest = trace(body, origin, rays)
    require(
        nearest.hit.all()
        and nearest.facing.all()
        and nearest.distance.max() < 0.019
        and nearest.distance.min() > 0.0001,
        "Unbacked or coplanar window",
    )
    profile = measure(new, stem)
    require(not profile["flags"] and profile["triangles"] == record["before"]["triangles"], "Invalid window")
    record["details"]["dormer_reveal"] = dict(
        faces=ids.tolist(),
        alignment_face=155,
        offset_m=0.06,
        before=before,
        after=after,
        backing=nearest.summary(),
        registration=registration,
        clear_openings=observations,
    )
    record["changes"].append("align_dormer_reveal")
    record.update(after=profile, output_sha256=sha(out))
    return out, record
