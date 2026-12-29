"""Source-pinned LOD2 texture transfers with explicit ownership of every derived map."""

from pathlib import Path
from dataclasses import replace as clone
import numpy as np
from PIL import Image

from geometry import read_mesh, measure
from pack import require, parse, sha
from panels import Panel, expand
from retopology import replace, verify_corners
from static_fbx import encode_fbx
from support import audit_support
from textures import png_profile
from cutouts import finish_texture, check_views

BOOTH = "BoothHarperCenter"
BOND = "BondSwiftCloister"
MITCHELL = "MitchellTower"
SOURCES = {
    MITCHELL: "c9facd1d22f1ce362af626fca9d003c13f41af525e902941b5cbe899bf840549",
    BOOTH: "225131db36ad96d73c1b368a32d6ff2fc4f1b8d022a279204f367f8cbaa6b80d",
    BOND: "24dce551cc68bac681107d137834a3e9dcbd1ee8a49af941b7b07a4c827ac47e",
}

# No shared texture may be overwritten by a recipe for a single consumer.
LIBRARY = "JohnCrerarLibrary"
COPIES = {
    MITCHELL: {
        "ControlMask": "batch01/BakerDining/BakerDining",
        "Emissive": "batch01/BartlettHall/BartlettHall",
        **{r: "batch02/HutchinsonCommons/HutchinsonCommons" for r in ("BaseColor", "MaskMap", "Normal")},
    },
    LIBRARY: {r: "batch01/BoothHarperCenter/BoothHarperCenter" for r in ("MaskMap", "Normal")},
    BOOTH: {r: "batch01/BakerDining/BakerDining" for r in ("ControlMask", "Emissive")},
    BOND: {r: "batch02/BondChapel/BondChapel" for r in ("BaseColor", "MaskMap", "Normal", "Emissive")},
}
PREFIX = "architectural_cutout_"


def derived(asset, role, source, target, directory):
    src = COPIES.get(asset, {}).get(role)
    suffix = "_LOD2_" + role + ".png"
    return src is not None and source == src + suffix and target == directory + "/" + asset + suffix


def recipe(asset):
    if asset == BOOTH:
        import booth

        return booth
    if asset == BOND:
        import cloister

        return cloister
    if asset == MITCHELL:
        import mitchell

        return mitchell
    raise ValueError(asset)


def panel(author, key, pixels):
    return Panel(*author.LAYOUT[key], (), key in author.TRANSPOSED, pixels=pixels)


def displayed(mesh, action, image):
    """For independent previews read the alpha from the delivered PNG, including transposed layouts."""
    author = recipe(action.removeprefix(PREFIX))
    alpha = np.asarray(image.getchannel("A"))[::-1]
    panels = {}
    counts = author.COUNTS.copy()
    if action == PREFIX + BOND:
        counts.update(author.screen_count(mesh, alpha))
    for key, count in counts.items():
        p = panel(author, key, b"")
        x, y, u, v = p.region()
        pixels = (alpha.T if p.transpose else alpha)[y:v, x:u].tobytes()
        panels[clone(p, pixels=pixels)] = count
    return expand(mesh, image, panels)


def detach_library(targets, folder, manifest):
    """Keep the library's two original 512 px maps next to the library itself."""
    origins = {}
    for role in COPIES[LIBRARY]:
        name = LIBRARY + "_LOD2_" + role + ".png"
        path = folder + "/" + name
        old = targets[name]
        require(
            derived(LIBRARY, role, old, path, folder) and path not in manifest, "Unknown library dependency"
        )
        targets[name] = path
        origins[path] = old
    return origins


def detached_only(root, manifest, rel, role):
    import posixpath

    if role not in COPIES[LIBRARY]:
        return False
    users = []
    for path in manifest:
        if not path.endswith("/settings.json"):
            continue
        folder = posixpath.dirname(path)
        for key, alias in parse((root / path).read_bytes()).get("sharedAssets", {}).items():
            if posixpath.normpath(posixpath.join(folder, alias)) == rel:
                users.append((folder, key))
    return users == [("batch02/" + LIBRARY, LIBRARY + "_LOD2_" + role + ".png")]


def bake(asset, source, maps, targets, root, dest, protected, manifest):
    require(sha(source.read_bytes()) == SOURCES[asset], "Unreviewed projection source")
    owner = recipe(asset)
    masks = owner.sheets(read_mesh(source.read_bytes()))
    if asset == BOND:
        # Independently checked while projecting the original LOD2. The new
        # island is only referenced after the silhouette comparison in prepare.
        full = (source.parent / (asset + ".fbx")).read_bytes()
        require(
            sha(full) == "dcd8ce7b4edaf1ccd64f625354e016f75b3bdc83e0e496547214a957e017d494",
            "Cloister Main changed",
        )
        masks["tracery"] = (None, None, owner.tracery(read_mesh(full)))
    out = {}
    copies = {}
    directory = source.parent.relative_to(root).as_posix()
    for role, rel in maps.items():
        src = root / rel
        name = asset + "_LOD2_" + role + ".png"
        target = directory + "/" + name
        with Image.open(src) as im:
            if role in owner.UNCHANGED:
                require(
                    im.size == (1024, 1024) and all(a == b == 0 for a, b in im.getextrema()),
                    "Shared map changed",
                )
                continue
            require(
                not png_profile(src)["flags"]
                and (role != "BaseColor" or im.mode == "RGB" or im.getextrema()[3][0] == 255),
                "Unexpected source map: " + rel,
            )
            if target != rel:
                require(
                    derived(asset, role, rel, target, directory) and target not in manifest,
                    "Unexpected derived texture",
                )
                copies[target] = rel
                targets[name] = target
            else:
                safe = rel not in protected or (asset == BOOTH and detached_only(root, manifest, rel, role))
                require(safe and list(targets.values()).count(rel) == 1, "Atlas has other consumers")
            result = owner.paint(im, masks, role)
            require(result.size == (1024, 1024), "Projection size")
            out[target] = finish_texture(dest / target, result, PREFIX + asset)
    return out, copies


def prepare(doc, mesh, source_id, windows, stem, maps, *, main_path=None):
    asset = stem.removesuffix("_LOD2")
    require(source_id == SOURCES[asset], "Unreviewed LOD2")
    author = recipe(asset)
    masks = author.sheets(mesh)
    plan = parse(Path(__file__).with_name("retained-faces.json").read_bytes()).get(stem)
    retained = None
    if plan is not None:
        ids = plan["keep"]
        require(
            plan["candidates"] == len(mesh.sizes)
            and sorted(set(ids)) == ids
            and 0 <= ids[0] <= ids[-1] < len(mesh.sizes),
            "Invalid source face selection",
        )
        retained = np.zeros(len(mesh.sizes), bool)
        retained[ids] = True
    keep, faces, charts, panes, core = author.build_parts(mesh, retained, masks)
    require(
        {panel(author, k, masks[k][2].tobytes()): v for k, v in author.COUNTS.items()} == panes,
        "Incomplete cutout sheets",
    )
    geo = doc.one("Objects").one("Geometry")
    if author.SCALE != 1:
        uv = geo.one("LayerElementUV").one("UV")
        uv.put(uv.array() * author.SCALE)
    replace(geo, mesh, keep, faces, charts)
    candidate = read_mesh(encode_fbx(doc))
    verify_corners(clone(mesh, uv=mesh.uv * author.SCALE), candidate, keep)
    require(
        len(candidate.sizes) == int(keep.sum()) + len(faces) <= 500 and not measure(candidate, stem)["flags"],
        "Invalid projected geometry",
    )
    with Image.open(maps["BaseColor"]) as im:
        shown = expand(candidate, im, panes)
    reference = mesh if asset != MITCHELL else author.exterior_reference(mesh, main_path)
    validation = check_views(reference, shown, windows, core)
    if asset == MITCHELL:
        from retopology import exterior

        validation["turret_source"] = dict(
            main_sha256=sha(main_path.read_bytes()),
            removed_slabs=4,
            restored_merlons=16,
            legacy_comparison=exterior(mesh, shown, windows),
        )
    audits = [audit_support(shown, w, np.ones(len(shown.sizes), bool), maps, baseline=mesh) for w in windows]
    require(all(a["passed"] for a in audits), "Projected support drift " + str(audits))
    validation["window_backing"] = audits
    return candidate, dict(
        method=PREFIX + asset,
        retained=int(keep.sum()),
        added=len(faces),
        triangles=len(candidate.sizes),
        details=dict(panels=sum(panes.values()), virtual_triangles=len(shown.sizes)),
        validation=validation,
    )
