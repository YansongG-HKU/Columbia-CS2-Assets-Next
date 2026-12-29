"""Case-sensitive CS2 texture dependencies for source validation and offline selection."""

from pathlib import PurePosixPath as P
import posixpath
import re
from pack import check_name, require

ROLES = ("BaseColor", "ControlMask", "Emissive", "MaskMap", "Normal")
ROLE = re.compile(r"^(.+?)(_LOD[12])?_(" + "|".join(ROLES) + r")\.png$")


def aliases(directory, stem, config, manifest, *, explicit=False):
    require(isinstance(config, dict), directory)
    resolved = {}
    shared = config.get("sharedAssets", {})
    require(isinstance(shared, dict), directory)
    for name, value in shared.items():
        m = ROLE.fullmatch(name)
        require(m and m[1] == stem and "/" not in name and isinstance(value, str), f"Invalid alias {name}")
        require(not value.startswith(("/", "\\")) and "\\" not in value and ":" not in value, value)
        if explicit:
            # Released settings can go up to sibling folders, but never through
            # a non-existent intermediate directory or outside this project.
            remaining = value
            while remaining.startswith("../"):
                remaining = remaining[3:]
            check_name(remaining)
        target = check_name(posixpath.normpath(posixpath.join(directory, value)))
        r = ROLE.fullmatch(P(target).name)
        require(r and r[3] == m[3] and target in manifest, f"Wrong role or missing alias {target}")
        local = directory + "/" + name
        require(
            local not in manifest or manifest[local] == manifest[target], f"Local map conflicts with {target}"
        )
        resolved[name] = target
    return resolved


def bindings(directory, stem, config, manifest, share_far=False, *, explicit=False):
    """Source packs may inherit maps. A Ready download must resolve all 15 names explicitly."""
    shared = aliases(directory, stem, config, manifest, explicit=explicit)
    result = {}
    for level in ("", "_LOD1", "_LOD2"):
        for role in ROLES:
            name = f"{stem}{level}_{role}.png"
            target = shared.get(name, check_name(directory + "/" + name))
            if (
                not explicit
                and target not in manifest
                and (level == "_LOD1" or (level == "_LOD2" and share_far))
                and name not in shared
            ):
                target = result[f"{stem}_{role}.png"]
            require(target in manifest, f"Unresolved {target}")
            result[name] = target
    return result


BINDING_COLUMNS = (
    "project asset tier role logical_name project_path shared_key other_directory sha256".split()
)


def inventory(project, info, config, manifest):
    """CSV and panel data must agree with both Ready settings and per-map build records."""
    stem = info["asset"]
    folder = check_name(info["directory"])
    linked = bindings(folder, stem, config, manifest, explicit=True)
    require(set(linked) == set(info["textures"]), "Different logical textures " + stem)
    rows = []
    for name, path in linked.items():
        record = info["textures"][name]
        require(
            record["path"] == path and record["output_sha256"] == manifest[path],
            "Inconsistent texture " + name,
        )
        match = ROLE.fullmatch(name)
        tier = match[2][1:] if match[2] else "Main"
        rows.append(
            [
                project,
                stem,
                tier,
                match[3],
                name,
                path,
                str(int(name in config.get("sharedAssets", {}))),
                str(int(posixpath.dirname(path) != folder)),
                manifest[path],
            ]
        )
    external = sorted({v for v in linked.values() if posixpath.dirname(v) != folder})
    return rows, external
