"""Recover 20261224 model-only pack members from a pinned tree, without loading LFS previews."""

import argparse
from collections import defaultdict
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath as Posix
import re
import stat
import subprocess
import zipfile


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def distinct(pairs):
    data = {}
    for key, value in pairs:
        require(key not in data, f"Duplicate JSON key {key}")
        data[key] = value
    return data


def parse(data):
    return json.loads(data, object_pairs_hook=distinct)


def check_name(name):
    require(
        isinstance(name, str)
        and name
        and not re.search(r'[\\:*?"<>|\x00-\x1f]', name)
        and not name.startswith("/"),
        name,
    )
    for part in name.split("/"):
        require(part not in ("", ".", "..") and part.rstrip(" .") == part, name)
        require(not re.match(r"(?i)^(con|prn|aux|nul|com\d|lpt\d) *(\.|$)", part), name)
    return name


def check_paths(names):
    seen = set()
    for name in names:
        key = check_name(name).casefold()
        require(key not in seen, f"Duplicate/case collision {name}")
        seen.add(key)


def ziprows(data):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        files = [f for f in z.infolist() if not f.is_dir()]
        check_paths(f.filename for f in files)
        require(sum(f.file_size for f in files) < 2**31, "Unexpectedly large model archive")
        for info in files:
            require(
                info.file_size < 256 * 1024**2
                and not info.flag_bits & 1
                and not stat.S_ISLNK(info.external_attr >> 16)
                and info.orig_filename == info.filename,
                info.filename,
            )
            yield info.filename, z.read(info)


def bundles(paths):
    pieces = defaultdict(dict)
    for n in sorted(paths):
        m = re.fullmatch(r"(.+\.zip)\.part([0-9]+)", n)
        if m:
            key, number = m[1], int(m[2])
            require(number not in pieces[key], n)
            pieces[key][number] = n
        else:
            yield n, [n]
    for key, parts in pieces.items():
        require(key not in paths and sorted(parts) == list(range(1, len(parts) + 1)), key)
        yield key, [parts[k] for k in sorted(parts)]


class Tree:
    def __init__(self, repo, revision):
        self.repo = Path(repo).resolve()
        self.cmd = ["git", "-C", str(self.repo)]
        self.revision = (
            subprocess.check_output(
                self.cmd + ["rev-parse", "--verify", "--end-of-options", revision + "^{commit}"]
            )
            .decode()
            .strip()
        )
        self.entries = {}
        for row in subprocess.check_output(self.cmd + ["ls-tree", "-rz", self.revision]).split(b"\0"):
            if row:
                header, rel = row.decode("utf-8").split("\t", 1)
                if header.startswith("100"):
                    self.entries[rel] = header.split()[-1]
        check_paths(self.entries)

    def __enter__(self):
        self.pipe = subprocess.Popen(
            self.cmd + ["cat-file", "--batch"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=dict(os.environ, GIT_NO_LAZY_FETCH="1"),
        )
        return self

    def __exit__(self, *args):
        self.pipe.stdin.close()
        self.pipe.stdout.close()
        self.pipe.wait()

    def read(self, rel):
        oid = self.entries[rel]
        self.pipe.stdin.write((oid + "\n").encode())
        self.pipe.stdin.flush()
        result = self.pipe.stdout.readline().split()
        if len(result) == 2 and result[1] == b"missing":
            raise FileNotFoundError(rel)
        require(len(result) == 3 and result[1] == b"blob" and result[0].decode() == oid, rel)
        n = int(result[2])
        data = self.pipe.stdout.read(n)
        require(len(data) == n and self.pipe.stdout.read(1) == b"\n", rel)
        require(hashlib.sha1(b"blob " + str(n).encode() + b"\0" + data).hexdigest() == oid, rel)
        return data


PREFIX = "texture-optimization/20261224/"
CONSOLIDATED = PREFIX + "consolidated/"
TYPES = (".fbx", ".png", ".json")


def pointer(file):
    if not file.startswith(b"version https://git-lfs.github.com/spec/v1"):
        return None
    lines = file.decode("ascii").splitlines()
    require(
        len(lines) == 3 and lines[0] == "version https://git-lfs.github.com/spec/v1",
        "Unsupported LFS pointer format",
    )
    oid = re.fullmatch("oid sha256:([0-9a-f]{64})", lines[1])
    count = re.fullmatch("size ([0-9]+)", lines[2])
    require(oid and count, "Invalid source pointer")
    return oid[1], int(count[1])


def lfs_path(store, oid):
    require(re.fullmatch("[0-9a-f]{64}", oid) is not None, "Invalid LFS oid")
    path = store / "objects" / oid[:2] / oid[2:4] / oid
    require(path.resolve().is_relative_to(store.resolve()), "LFS path escapes store")
    return path


def load_lfs(store, oid, size):
    if store is None:
        return None
    path = lfs_path(store, oid)
    if not path.is_file():
        return None
    require(path.stat().st_size == size, f"Wrong size for LFS object {oid}")
    data = path.read_bytes()
    require(sha(data) == oid, f"Corrupt LFS object {oid}")
    return data


def supplement_sources(path):
    """Permit a single archive, a single loose input, or a supplement directory."""
    root = Path(path)
    allowed = TYPES + (".zip",)
    require(
        root.is_dir() or (root.is_file() and root.suffix.lower() in allowed),
        "Missing or unsupported supplement " + root.name,
    )
    files = [root] if root.is_file() else sorted(root.rglob("*"))
    for file in files:
        if not file.is_file() or file.suffix.lower() not in allowed:
            continue
        label = check_name(file.name if root.is_file() else file.relative_to(root).as_posix())
        require(
            file.resolve().is_relative_to(root.resolve()) and not file.is_symlink(),
            "Supplement outside root " + label,
        )
        maximum = 2**31 if file.suffix.lower() == ".zip" else 256 * 1024**2
        require(file.stat().st_size < maximum, "Oversized supplement " + label)
        yield "supplement/" + label, file.read_bytes()


def collect(tree, out, *, partial=False, supplements=(), campus_base=None, lfs=None):
    """Map exact candidate hashes back to content, even if the original normalized ZIP is absent."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sets = {}
    sources = {}
    pointers = defaultdict(list)
    archives, unavailable = {}, []
    catalog = {}
    paths = [n for n in tree.entries if n.startswith(("model-qa/", "model-stage/", PREFIX))]
    groups = dict(bundles(paths))
    unified = CONSOLIDATED + "manifest.json" in groups
    target = {}
    for path in sorted(groups):
        if not path.startswith(PREFIX) or not path.endswith(".zip"):
            continue
        try:
            data = b"".join(tree.read(name) for name in groups[path])
            root = Posix(path).parent
            meta = parse(tree.read(str(root / "manifest.json")))
        except FileNotFoundError as exc:
            if not partial:
                raise
            unavailable.append(str(exc))
            continue
        expected = [
            i.get("delta_sha256", i.get("overlay_sha256"))
            for i in (meta if isinstance(meta, list) else [meta])
        ]
        require(sha(data) in expected, f"Delta digest mismatch {path}")
        contents = dict(ziprows(data))
        manifest = parse(contents["CANDIDATE-MEMBERS.json"])
        check_paths(manifest)
        sets[path] = manifest
        if path.startswith(CONSOLIDATED) or not unified:
            require(not target.keys() & manifest.keys(), "Ambiguous final manifest")
            target.update(manifest)
        if "SOURCE-MEMBERS.json" in contents:
            sources[path] = parse(contents["SOURCE-MEMBERS.json"])
    if not partial:
        require(
            target and (not unified or sum(k.startswith(CONSOLIDATED) for k in sets) == 1),
            "No final pack manifest",
        )
    additions, extra_groups, material = {}, {}, {}
    if "ASSET_FILE_INDEX_20261013.csv" in tree.entries and target:
        from campus_inputs import supplemental

        additions, extra_groups, material = supplemental(tree, target, campus_base, unavailable, partial)
    check_paths([*target, *additions])
    wanted = defaultdict(list)
    for name, digest in {**target, **additions}.items():
        require(re.fullmatch("[0-9a-f]{64}", digest), name)
        wanted[digest].append(name)
    found = {}
    comparisons = {}

    def register(name, data):
        digest = sha(data)
        if name.lower().endswith((".fbx", ".png")) or name.endswith("settings.json"):
            catalog[name] = digest
        if digest not in wanted or digest in found:
            return
        for rel in wanted[digest]:
            file = out / "reference" / rel
            require(file.resolve().is_relative_to((out / "reference").resolve()), rel)
            file.parent.mkdir(exist_ok=True, parents=True)
            if file.exists():
                require(sha(file.read_bytes()) == digest, f"Existing output differs {rel}")
            else:
                with file.open("xb") as fp:
                    fp.write(data)
            require(sha(file.read_bytes()) == digest, rel)
        found[digest] = name

    def inventory(name, data, depth=0):
        if name.lower().endswith(".zip"):
            require(depth < 3, "Unexpected recursive ZIP")
            archives[name] = sha(data)
            for child, member in ziprows(data):
                inventory(name + "!" + child, member, depth + 1)
        else:
            register(name, data)

    for rel, blob in material.items():
        register("supplemental/" + rel, blob)

    for path, parts in groups.items():
        if not path.lower().endswith(TYPES + (".zip",)):
            continue
        try:
            raw = b"".join(tree.read(x) for x in parts)
            info = pointer(raw)
            if info is not None:
                pointers[info[0]].append(path)
                raw = load_lfs(lfs, *info)
                if raw is None:
                    unavailable.append(path)
                    continue
            inventory(path, raw)
        except FileNotFoundError as exc:
            if not partial:
                raise
            unavailable.append(str(exc))
    for rel in tree.entries:
        if rel.startswith(("model-qa/", "model-stage/", PREFIX)) or not rel.lower().endswith(TYPES):
            continue
        if not ("/fbx/" in rel or "/textures/" in rel or rel.endswith("settings.json")):
            continue
        try:
            b = tree.read(rel)
        except FileNotFoundError:
            if not partial:
                raise
            continue
        info = pointer(b)
        if info is not None:
            pointers[info[0]].append(rel)
            if info[0] not in wanted or info[0] in found:
                continue
            b = load_lfs(lfs, *info)
            if b is None:
                continue
        register(rel, b)
    for root in supplements:
        for label, raw in supplement_sources(root):
            inventory(label, raw)
    for path, source in sources.items():
        comparisons[path] = {
            "source_members": len(source),
            "optimized_members": len(sets[path]),
            "unchanged": sum(sets[path].get(n) == v for n, v in source.items()),
        }
    missing = {p: {"sha256": h, "pointers": pointers.get(h, [])} for p, h in target.items() if h not in found}
    evidence = dict(
        commit=tree.revision,
        complete=bool(target) and not missing and not unavailable,
        expected=target,
        recovered={p: found[h] for p, h in target.items() if h in found},
        missing=missing,
        unavailable=unavailable,
        archives=archives,
        lfs_files=sum(map(len, pointers.values())),
        comparisons=comparisons,
    )
    for filename, obj in (
        ("recovery.json", evidence),
        ("catalog.json", catalog),
        ("pointers.json", pointers),
    ):
        (out / filename).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        tree.repo.name,
        "expected",
        len(target),
        "missing",
        len(missing),
        "unavailable",
        len(unavailable),
        "archives",
        len(archives),
        "complete",
        evidence["complete"],
    )
    inputs = {k: v for k, v in target.items() if k.endswith((".png", ".fbx", "/settings.json"))}
    replaced = {}
    origin = "candidate_member_hashes"
    # The bridge overlay was issued against a local archive before path sanitation.
    # Use the committed mesh identity, never present it as the earlier ZIP identity.
    pre = "model-qa/20261224-0500/"
    sky = pre + "model-qa-manifest.json"
    if sky in tree.entries and target and not unavailable:
        receipt = parse(tree.read(sky))
        require(len(receipt["files"]) == 352 and len(receipt["families"]) == 11, "Bridge checkpoint drift")
        require(
            all(
                tree.entries[pre + n] == v["sha"] and len(tree.read(pre + n)) == v["size"]
                for n, v in receipt["files"].items()
            ),
            "Bridge checkpoint mismatch",
        )
        (baseline,) = sources.values()
        maps = [n for n in baseline if n.endswith((".png", "/settings.json"))]
        require(
            len(maps) == 267 and all(sha(tree.read(pre + n)) == baseline[n] for n in maps),
            "Bridge overlay differs in non-FBX inputs",
        )
        require(
            {p for p in inputs if p.endswith(".fbx")} == {p for p in receipt["files"] if p.endswith(".fbx")},
            "Bridge mesh set drift",
        )
        for name in inputs:
            if not name.endswith(".fbx"):
                continue
            b = tree.read(pre + name)
            if sha(b) != inputs[name]:
                require(name in missing, "Two inconsistent bridge inputs")
                replaced[name] = {
                    "archive_sha256": inputs[name],
                    "git_blob": tree.entries[pre + name],
                    "repository_sha256": sha(b),
                }
                inputs[name] = sha(b)
                path = out / "reference" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists():
                    require(sha(path.read_bytes()) == sha(b), name)
                else:
                    with path.open("xb") as fp:
                        fp.write(b)
        origin = "pinned_bridge_meshes_plus_hash_verified_maps"
    from sculptures import RECEIPT

    if (
        RECEIPT in tree.entries
        and inputs
        and all(
            h in found or name.endswith(".fbx")
            for name, h in inputs.items()
            if name.startswith(("batch02/ColumbiaAlmaMaterScan/", "batch02/NA_PhilosophyHall_RodinThinker/"))
        )
    ):
        from sculptures import select as select_sculptures

        replaced.update(select_sculptures(tree, out, inputs))
        origin = "candidate_members_plus_portable_sculptures"
    from chapel import CANDIDATE

    if CANDIDATE in tree.entries and inputs and not unavailable and not any(n in missing for n in inputs):
        from chapel import select

        replaced.update(select(tree, out, inputs))
        origin = "next_separated_body_with_verified_retained_corners"
    if additions:
        inputs.update(additions)
        origin = "candidate_members_plus_staged_and_indexed_campus"
    from textures import ROLE

    auxiliary = {
        name: digest
        for name, digest in inputs.items()
        if name.endswith(".png") and not ROLE.fullmatch(Posix(name).name)
    }
    for name in auxiliary:
        del inputs[name]
    outstanding = [name for name in inputs if inputs[name] not in found and name not in replaced]
    active = dict(
        commit=tree.revision,
        expected=inputs,
        origin=origin,
        changes=replaced,
        extra_groups=extra_groups,
        auxiliary=auxiliary,
        pending=outstanding,
        complete=bool(inputs) and not outstanding and not unavailable,
    )
    (out / "inputs.json").write_text(json.dumps(active, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("Active model inputs", len(inputs), "substitutions", len(replaced), "pending", len(outstanding))
    return active


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path)
    parser.add_argument("revision")
    parser.add_argument("out", type=Path)
    parser.add_argument("--campus-base", type=Path)
    parser.add_argument("--lfs", type=Path, help="Location of git-lfs storage containing objects/")
    parser.add_argument(
        "--supplement",
        action="append",
        default=[],
        help="Archive, loose source or directory. Repeat for multiple inputs.",
    )
    parser.add_argument(
        "--partial", action="store_true", help="Report incomplete downloads, never certify them."
    )
    args = parser.parse_args()
    with Tree(args.repo, args.revision) as tree:
        result = collect(
            tree,
            args.out,
            partial=args.partial,
            supplements=args.supplement,
            campus_base=args.campus_base,
            lfs=args.lfs,
        )
    if not result["complete"]:
        raise SystemExit(2)
