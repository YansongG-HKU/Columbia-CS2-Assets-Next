"""Sensitivity to replacing the imported per-corner directions with Blender vertex normals.

Use an isolated Blender Python runtime. This command never saves an FBX, modifies
an import setting, or treats this alternative shading mode as an Editor result.
"""

from pathlib import Path
import argparse
import json
import re
import sys

if __name__ == "__main__" and sys.flags.isolated:
    sys.path.append(str(Path(__file__).resolve().parent))

from pack import parse, require, sha, check_name

PROJECTS = ("Next", "Columbia", "Penn", "Chicago", "Skybridge")
FIELDS = ["against_face", "all_tangent", "against_authored"]
HEAD = [
    "project",
    "placement",
    "path",
    "output_sha256",
    "triangles",
    "blender_minimum_dot",
    *FIELDS,
    "union_faces",
]
FORMAT = "cs2-point-sensitivity-1"


def risk(points, corners, faces):
    """All arrays are in the same world basis and expanded in triangle order."""
    import numpy as np

    require(
        len(points) == len(corners) == 3 * len(faces) > 0
        and all(v.ndim == 2 and v.shape[1] == 3 and np.isfinite(v).all() for v in (points, corners, faces)),
        "Invalid comparison data",
    )
    dots = np.einsum("ijk,ik->ij", points.reshape(-1, 3, 3), faces)
    other = np.einsum("ij,ij->i", points, corners).reshape(-1, 3)
    return {
        k: np.flatnonzero(v).tolist()
        for k, v in zip(
            FIELDS, (dots.min(1) < -0.01, (abs(dots) < 0.01).all(axis=1), other.min(1) < -0.98), strict=True
        )
    }


def valid_version(v):
    return isinstance(v, list) and len(v) == 3 and all(type(i) is int and i >= 0 for i in v) and v[0] > 0


def verify(report, project, targets=None):
    require(
        report["format"] == FORMAT
        and report["project"] == project
        and project in PROJECTS
        and report["editor"] == "untested"
        and valid_version(report["blender"]),
        "Point-normal report identity",
    )
    rows = []
    seen = {}
    for rec in report["files"]:
        group = rec["placement"]
        path = check_name(rec["path"])
        require(
            isinstance(group, str) and re.fullmatch(r"[0-9a-f]{64}", rec["sha256"]), "Invalid FBX reference"
        )
        if group:
            require(project == "Chicago" and "/" not in check_name(group), "Invalid placement")
        key = (project, group, path)
        require(key not in seen and path.endswith(".fbx"), "Repeated point-normal row")
        seen[key] = rec["sha256"]
        n = rec["triangles"]
        require(
            type(n) is int
            and n > 0
            and type(rec["corner_min"]) in (int, float)
            and 0 < rec["corner_min"] <= 1.000000001,
            "Invalid authored normals",
        )
        data = rec["ids"]
        require(
            set(data) == set(FIELDS)
            and all(
                isinstance(seq, list)
                and all(type(i) is int and 0 <= i < n for i in seq)
                and seq == sorted(set(seq))
                for seq in data.values()
            ),
            "Wrong risk face list",
        )
        union = set().union(*data.values())
        rows.append([*key, seen[key], n, rec["corner_min"], *(len(data[k]) for k in FIELDS), len(union)])
    require(rows and (targets is None or seen == targets), "Point-normal study coverage")
    return rows


def table(reports, normals, baselines, joints=None):
    """Reconcile identities, per-file counts and the measured custom corner baseline."""
    ref = {}
    for row in normals:
        key = (row["project"], row["placement"], row["path"])
        require(key not in ref, "Duplicate reference")
        ref[key] = row
    require(
        set(reports) == set(baselines) == {k[0] for k in ref} and reports,
        "Missing project for point sensitivity",
    )
    require(("Chicago" in reports) == (joints is not None), "Missing or unexpected assembly readback")
    data = []
    for p in sorted(reports):
        targets = {k: row["output_sha256"] for k, row in ref.items() if k[0] == p}
        rows = verify(reports[p], p, targets)
        check = baselines[p]
        require(
            check["project"] == p
            and check["blender"] == reports[p]["blender"]
            and check["complete"] is True
            and check["stage"] == "readback"
            and not check["failures"]
            and not check["pending"]
            and {(p, "", rel): entry["sha256"] for rel, entry in check["paths"].items()}
            == {k: v for k, v in targets.items() if not k[1]}
            and set(check["results"]) == {v for k, v in targets.items() if not k[1]},
            "Point study and Blender baseline differ",
        )
        if p == "Chicago":
            require(
                joints["blender"] == check["blender"]
                and joints["revision"] == check["revision"]
                and {path: r["sha256"] for path, r in joints["files"].items()}
                == {k[1] + "/" + k[2]: v for k, v in targets.items() if k[1]},
                "Different assembly readback",
            )
        for record in rows:
            _, group, path, h, n, facing = record[:6]
            test = joints["files"][group + "/" + path] if group else check["results"][h]
            require(
                "error" not in test
                and test["changed_normals_1deg"] == 0
                and test["triangles"] == n
                and test["min_corner_face_cos"] == facing,
                "Different point-normal reference " + path,
            )
            source = ref[tuple(record[:3])]
            require(
                int(source["corners"]) == record[4] * 3 and float(source["blender_minimum_dot"]) == record[5],
                "Point test changed baseline",
            )
        data.extend(rows)
    return [HEAD, *data]


def attach(home, projects, normals, models):
    tables = {p: parse((home / "point-normals" / (p + ".json")).read_bytes()) for p in projects}
    baselines = {p: parse((home / p / "blender-readback.json").read_bytes()) for p in projects}
    joints = parse((home / "Chicago/joint-readback.json").read_bytes()) if "Chicago" in projects else None
    header, *rows = table(tables, normals, baselines, joints)
    by_directory = {(m["p"], m["dir"]): m for m in models}
    require(len(by_directory) == len(models), "Ambiguous model key")
    sources = {}
    for row in rows:
        project, placement, path = row[:3]
        if placement:
            continue
        record = by_directory[project, path.rsplit("/", 1)[0]]
        stats = sources.setdefault(record["id"], [0, 0, 0])
        stats[0] += 1
        stats[1] += int(row[-1] > 0)
        stats[2] += row[-1]
    for m in models:
        scanned, affected, total = sources[m["id"]]
        require(scanned == m["count"], "Missing FBX sensitivity rows")
        m["averagedFaces"] = total
        if total:
            m["tags"].append("averaging")
            m["special"].append(
                f"保留分离法线。Blender 按面角导入时未检出朝内角点。若改用顶点平均法线，{affected} 个 FBX 中有 {total:,} 个面需复查。"
            )
    return [header, *rows]


def jobs(blender, home, p):
    root = home / p
    primary = parse((root / "blender-readback.json").read_bytes())
    require(
        primary["complete"] and primary["blender"] == list(blender.bpy.app.version),
        "Blender baseline missing",
    )
    for rel, h, path, _, expected in blender.candidate_jobs(root, home / "Ready" / p):
        require(primary["paths"][rel]["sha256"] == h, "Stale primary file")
        yield "", rel, h, path, expected, primary["results"][h]
    if p == "Chicago":
        prior = parse((root / "joint-readback.json").read_bytes())
        overlay = (root / "assembly-joins.json").read_bytes()
        require(
            prior["study"] == sha(overlay) and prior["blender"] == primary["blender"], "Stale alternate study"
        )
        build = parse((root / "build.json").read_bytes())
        seen = set()
        for group, g in parse(overlay)["groups"].items():
            for tier in g["layers"].values():
                for asset, edit in tier["edits"].items():
                    begin = build["families"][asset]["meshes"][edit["stem"]]
                    expected = dict(begin["after"], triangles=edit["triangles"], vertices=edit["vertices"])
                    label = check_name(group + "/" + edit["path"])
                    test = prior["files"][label]
                    require(
                        label not in seen
                        and test["sha256"] == edit["after"]
                        and edit["before"] == begin["output_sha256"],
                        label,
                    )
                    seen.add(label)
                    yield group, edit["path"], edit["after"], root / "joint-options" / label, expected, test
        require(seen == prior["files"].keys(), "Extra assembly results")


def measure(home, p, runtime):
    import blender_check as blender

    blender.configure(runtime)
    result = dict(
        format=FORMAT, project=p, blender=list(blender.bpy.app.version), editor="untested", files=[]
    )
    target = home / "point-normals" / (p + ".json")
    require(target.resolve() == target.absolute() and not target.is_symlink(), "Invalid target")
    for index, (group, rel, h, path, expected, prior) in enumerate(jobs(blender, home, p), 1):
        require(path.resolve() == path.absolute() and blender.digest(path) == h, "Changed export " + rel)
        stats = blender.validate_export(path.resolve(), expected, point_check=True)
        ids = stats.pop("point_check")
        require(
            stats["triangles"] == prior["triangles"]
            and stats["vertices"] == prior["vertices"]
            and abs(stats["min_corner_face_cos"] - prior["min_corner_face_cos"]) < 1.0e-6,
            "Different Blender import " + rel,
        )
        result["files"].append(
            dict(
                placement=group,
                path=rel,
                sha256=h,
                triangles=stats["triangles"],
                corner_min=prior["min_corner_face_cos"],
                ids=ids,
            )
        )
        if index % 25 == 0:
            blender.reset()
            print(p, index, rel, flush=True)
    records = verify(result, p)
    raw = (json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n").encode()
    target.parent.mkdir(exist_ok=True)
    if not target.exists():
        with target.open("xb") as f:
            f.write(raw)
    require(target.read_bytes() == raw, "Different prior point-normal results")
    print(
        "Reimported",
        p,
        len(records),
        "meshes, potential affected",
        sum(r[-1] > 0 for r in records),
        "triangles",
        sum(r[-1] for r in records),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    parser.add_argument("project", choices=PROJECTS)
    parser.add_argument("--runtime", type=Path, required=True)
    args = parser.parse_args()
    require(sys.flags.isolated and args.home.resolve() == args.home.absolute(), "Isolated runtime required")
    measure(args.home, args.project, args.runtime)
