"""Construct reproducible, chart-preserving repairs to coincident finishes.

Selection uses two sets of deterministic body-only probes. A separate
validation pass checks the exported endpoints (including virtual openings).
"""

from PIL import Image
import numpy as np

from cutouts import displayed
from depth_check import oriented, probes, SECOND, VIEWS
from pack import require, sha
from surface_choice import Contact
from surface_split import Body
from surface_reserve import choices, redundant, invisible

BELOW = [(i, h) for i in range(0, 360, 30) for h in (-18, -48)] + [(0, -90)]


def angles(bridge):
    return [(512, VIEWS), (640, SECOND)] + ([(512, BELOW)] if bridge else [])


def sample(shown, palette, bridge, pairs=None):
    if pairs is None:
        pairs = oriented(shown)
    tables = []
    summary = []
    for res, views in angles(bridge):
        w, record = probes(shown, palette, pairs, res, views)
        tables.append(w[:, :3])
        summary.append(record)
    return pairs, sum(tables), summary


def image_of(raw, source, texture):
    with Image.open(source) as image:
        shown = displayed(raw, texture, image) if texture["after"].get("clipped") else raw
        palette = np.asarray(image.convert("RGB"))
    return shown, palette


def contacts(raw, mesh, shown, pairs, weights):
    return Contact(Body(raw, mesh), shown, pairs, weights)


def pack_changes(edits, hide):
    return dict(cuts=[[e.parents.tolist(), e.above.tolist()] for e in edits], hidden=list(map(int, hide)))


def select(
    obj, shown, windows, ceiling, compact=False, all_visible=False, allow_subsets=True, extra_views=()
):
    plan = choices(obj, ceiling, compact, all_visible)
    edits = [part for item in plan for part in item.parts]
    size = len(obj.body.mesh.sizes)
    removed = []
    hidden = []
    if ceiling is not None and edits:
        excess = size + sum(part.cost for part in edits) - ceiling
        if excess > 0:
            removed = redundant(obj, shown, edits, excess)
            edits += removed
        if excess > len(removed):
            hidden = invisible(
                obj.body, shown, edits, windows, excess - len(removed), extra_views=extra_views
            )
        excess -= len(removed) + len(hidden)
        if excess > 0 and allow_subsets:
            # Never exceed a LOD limit. Fallback only at the level of a
            # complete contact group, not arbitrary pieces of a trimmed face.
            # Keep reserve occluders in the model.
            by_cost = sorted((g for g in plan if g.cost > 0), key=lambda g: g.score / g.cost)
            for group in by_cost:
                keys = {id(part) for part in group.parts}
                edits = [e for e in edits if id(e) not in keys]
                excess -= group.cost
                if excess <= 0:
                    break
            require(excess <= 0, "Cannot meet budget using contact groups")
            hidden = hidden[: max(0, len(hidden) + excess)]
    return edits, hidden, len(removed)


def plan_mesh(
    binary,
    name,
    mesh,
    shown,
    pairs,
    weights,
    windows,
    ceiling=None,
    compact=False,
    all_visible=False,
    stabilize=False,
    refine=False,
    quantized=False,
    trim_fragments=True,
):
    obj = contacts(binary, mesh, shown, pairs, weights)
    obj.body.stabilize = stabilize
    obj.body.trim_fragments = trim_fragments
    obj.refine = refine
    require(not quantized or name.endswith("_LOD2"), "Only for reviewed far meshes")
    obj.body.quantized = quantized
    angles = ()
    if refine:
        from surface_review import holdouts

        angles = holdouts(compact)
    edits, hidden, redundant_count = select(
        obj, shown, windows, ceiling, compact, all_visible, extra_views=angles
    )
    if not edits:
        return None
    data, new, profile, stats = obj.body.write(binary, name, edits, hidden)
    if ceiling is not None:
        require(profile["triangles"] <= ceiling, "Exceeded LOD budget")
    require(data != binary, "No body edit")
    record = dict(
        before=sha(binary), after=sha(data), stem=name, stabilize_uv=stabilize, **pack_changes(edits, hidden)
    )
    if quantized:
        record["quantized_affine"] = True
    if trim_fragments:
        record["trim_fragments"] = True
    return data, new, profile, dict(**stats, covered_reserve=redundant_count), record
