"""Load all main mesh coordinates from the recorded Chicago group scenes.

Run in isolated Blender Python after blender_check.py has indexed the archive.
Scratch arrays are derived locally. They are not alternative FBX inputs.
"""

import argparse
import json
from pathlib import Path
import sys

# These names identify the object sets, even if a scene filename changes.
GROUPS = {
    "BlaineJuddBelfield": "BelfieldHall BlaineHall JuddHall",
    "BondSwift": "BondChapel BondSwiftCloister SwiftHall",
    "IdaBurton": "BurtonJudsonCourts IdaNoyesHall",
    "Saieh": "SaiehHall SaiehNorthPavilion SaiehWoodlawn5740 SaiehWoodlawn5750",
    "BlakeCobb": "CobbLectureHall GatesBlakeHall",
    "Harper": "ClassicsBuilding GatesBlakeHall GoodspeedHall HarperMemorialLibrary StuartHall WieboldtHall",
    "Midway": "MidwayStudios TaftHouse",
    "Tower": "HutchinsonCommons MandelHall MitchellTower ReynoldsClubhouse",
    "WomensQuadrangle": "BeecherHall FosterHall GreenHall KellyHall",
    "HullCourt": "AnatomyBuilding CulverHall ErmanBiologyCenter ZoologyBuilding",
    "Law": "DAngeloLawLibrary LawClassroomAdministration",
    "HistoricLabs": "JuddHall SunnyGymnasium",
    "Grossman": "RGGEast RGGWest",
    "Ryerson": "EckhartHall KentChemicalLaboratory RyersonLaboratory",
    "Woodlawn": "WoodlawnDining WoodlawnResidential",
    "CampusNorth": "BakerDining CampusNorthResidential",
    "MaxPalevsky": "MaxPalevskyCentral MaxPalevskyEast MaxPalevskyWest",
    "Smart": "CochraneWoods SmartMuseum",
}


def scenes(evidence):
    from pack import parse, require

    inventory = parse((evidence / "blender-sources.json").read_bytes())
    inputs = parse((evidence / "inputs.json").read_bytes())
    require(inventory["revision"] == inputs["commit"] and inventory["complete"], "Incomplete scene check")
    patches = parse((evidence / "variants.json").read_bytes())
    require(
        patches["active"] == inventory["revision"] and not patches["pending"], "Unverified scene revisions"
    )
    deltas = patches["deltas"]
    parents = {r["after"]: r["before"] for r in deltas.values() if r["target"].endswith(".blend")}
    names = {Path(k).stem for k in inputs["expected"] if k.endswith(".fbx") and "_" not in Path(k).stem}
    lookup = {frozenset(v.split()): k for k, v in GROUPS.items()}
    rows = {}
    for name, path in inventory["paths"].items():
        items = inventory["results"][path["sha256"]]["meshes"]
        objects = {r["object"]: r for r in items if r["object"] in names}
        if len(objects) < 2:
            continue
        key = lookup[frozenset(objects)]
        rank = ("original", "oct12", "oct13", "november", "variant").index(name.split("/")[0])
        digest = path["sha256"]
        lineage = []
        ancestor = digest
        if name.startswith("variant/"):
            rec = deltas[name.split("/", 1)[1]]
            require(rec["after"] == digest and rec["verified"], "Scene delta mismatch")
            while ancestor in parents:
                ancestor = parents[ancestor]
                require(ancestor not in lineage and ancestor != digest, "Cyclic scene history")
                lineage.append(ancestor)
        rows.setdefault(key, []).append(
            dict(scene=name, sha256=digest, rank=rank, parents=lineage, members=objects)
        )
    require(set(rows) == set(GROUPS), "Unaccounted Chicago assemblies")
    for revisions in rows.values():
        # Prefer descendants of earlier revisions. For sibling studies use
        # contact / near-view surveys before parallel map or far studies.
        superseded = {h for g in revisions for h in g["parents"]}
        revisions.sort(key=lambda g: (g["sha256"] in superseded, -g["rank"], g["scene"]))
    return rows


def write(evidence, runtime, base, history):
    sys.path.append(str(Path(__file__).resolve().parent))
    import blender_check as offline

    offline.configure(runtime)
    import numpy as np
    from pack import require, sha

    catalog = {
        n: (h, p)
        for n, h, p, kind, _ in offline.source_jobs(evidence, None, base, history)
        if kind == "scene"
    }
    groups = scenes(evidence)
    dest = evidence / "scene-points"
    dest.mkdir(exist_ok=True)
    index = {}
    for key, group in ((k, g) for k, items in groups.items() for g in items):
        if group["sha256"] in index:
            continue
        h, p = catalog[group["scene"]]
        require(h == group["sha256"], key)
        scratch = {}
        offline.read_source(p, "scene", h)
        for asset, m in group["members"].items():
            obj = offline.bpy.data.objects[asset]
            mesh = obj.data
            require(len(mesh.vertices) == m["vertices"] and len(mesh.loops) > 0, "Scene topology mismatch")
            raw = np.empty(len(mesh.vertices) * 3, np.float32)
            mesh.vertices.foreach_get("co", raw)
            ix = np.empty(len(mesh.loops), np.int32)
            mesh.loops.foreach_get("vertex_index", ix)
            mat = np.asarray(obj.matrix_world)
            pos = raw.reshape(-1, 3) @ mat[:3, :3].T + mat[:3, 3]
            pos = pos[:, [0, 2, 1]] * [1.0, 1.0, -1.0]
            sample = np.linspace(0, len(pos) - 1, min(384, len(pos)), dtype=int)
            require(np.allclose(pos[sample], m["landmarks_y_up"], atol=0.000001, rtol=0), "Landmarks changed")
            scratch[asset] = pos[np.unique(ix)]
        path = dest / (h + ".npz")
        np.savez_compressed(path, **scratch)
        index[h] = sha(path.read_bytes())
        print(key, len(scratch), sum(len(v) for v in scratch.values()), index[h], flush=True)
    offline.reset()
    (dest / "checksums.json").write_text(json.dumps(index, sort_keys=True, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("evidence", type=Path)
    for key in ("runtime", "base", "history"):
        p.add_argument("--" + key, type=Path, required=True)
    write(**vars(p.parse_args()))
