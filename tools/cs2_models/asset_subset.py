"""Copy individual Ready models and their real texture dependencies from a pinned ZIP."""

import argparse
from contextlib import contextmanager
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
import posixpath
import re
import stat
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile

from pack import check_name, check_paths, parse, require, sha
from replay import LIMIT, create, digest, file_bytes, validate
from texture_bindings import bindings


@contextmanager
def open_project(path, expected, project):
    """Pin the complete archive before reading any index embedded in it."""
    expected = digest(expected)
    with path.open("rb") as stream:
        h = hashlib.sha256()
        while block := stream.read(1024**2):
            h.update(block)
        require(h.hexdigest() == expected, "Archive SHA-256 mismatch")
        stream.seek(0)
        with ZipFile(stream) as z:
            yield Catalog(z, expected, project)


class Catalog:
    def __init__(self, archive, expected, project):
        self.archive = archive
        self.expected = expected
        check_paths(archive.namelist())
        for entry in archive.infolist():
            require(
                entry.orig_filename == entry.filename
                and not entry.flag_bits & 1
                and stat.S_IFMT(entry.external_attr >> 16) in (0, stat.S_IFREG)
                and entry.compress_type in (ZIP_STORED, ZIP_DEFLATED)
                and 0 < entry.file_size < LIMIT,
                "Unsupported ZIP member " + entry.filename,
            )
        names = set(archive.namelist())
        prefixes = [
            q for q in ("QA/", "records/" + check_name(project) + "/QA/") if q + "index.json" in names
        ]
        require(len(prefixes) == 1, "Select a single known project from a model or review ZIP")
        qa = prefixes[0]
        raw = archive.read(qa + "index.json")
        doc = self.doc = parse(raw)
        validate(doc)
        test = parse(archive.read(qa + "validation.json"))
        require(
            project == doc["project"]
            and test["index_sha256"] == sha(raw)
            and all(test[k] == doc[k] for k in ("project", "revision", "editor", "release")),
            "Project or validation mismatch",
        )
        self.credits = archive.read(qa + "CREDITS.md") if qa + "CREDITS.md" in names else None
        require(project != "Columbia" or self.credits, "Missing Columbia attribution")
        self.prefix = dest = "Ready/" + project + "/"
        require(
            {s for s in names if s.startswith(dest)} == {dest + p for p in doc["files"]},
            "Different project contents",
        )

        csv_data = archive.read(qa + "models.csv").decode("utf-8-sig")
        table = csv.DictReader(StringIO(csv_data, newline=""))
        require(table.fieldnames and len(set(table.fieldnames)) == len(table.fieldnames), "CSV columns")
        self.models = {}
        for row in table:
            asset = row["asset"]
            require(
                row["project"] == project
                and row["source_revision"] == doc["revision"]
                and re.fullmatch(r"[A-Za-z0-9_]+", asset)
                and asset not in self.models,
                "Wrong or duplicate model row",
            )
            self.models[asset] = row
        folders = [v["directory"] for v in self.models.values()]
        check_paths(folders)
        check_paths(self.models)
        require(
            len(folders) == test["families"]
            and set(folders) == {posixpath.dirname(k) for k in doc["files"] if k.endswith("/settings.json")},
            "Different model list",
        )

    def read(self, path):
        row = self.doc["files"][path]
        entry = self.archive.getinfo(self.prefix + path)
        require(entry.file_size == row["size"], "Wrong size " + path)
        content = self.archive.read(entry)
        require(sha(content) == row["sha256"], "Different bytes " + path)
        return content

    def dependencies(self, selected, read):
        files = self.doc["files"]
        paths = set()
        for name in selected:
            row = self.models[name]
            folder = row["directory"]
            config = folder + "/settings.json"
            textures = set(bindings(folder, name, parse(read(config)), files, explicit=True).values())
            meshes = {p for p in files if posixpath.dirname(p) == folder and p.endswith(".fbx")}
            stem = folder + "/" + name
            require(
                all(stem + s + ".fbx" in meshes for s in ("", "_LOD1", "_LOD2"))
                and all(
                    re.fullmatch(re.escape(stem) + r"(?:_LOD[12])?(?:_Win|_Gls|_Gra|_Wat|_Wim)?\.fbx", m)
                    for m in meshes
                )
                and len(meshes) == int(row["FBX_count"])
                and len(textures) == int(row["physical_maps_used"]),
                "Unexpected geometry or texture count " + name,
            )
            paths.update({config} | meshes | textures)
        return paths

    def extract(self, selected, target):
        require(selected and len(set(selected)) == len(selected), "Select distinct asset names")
        for name in selected:
            require(name in self.models, "Unknown asset " + name)
        paths = self.dependencies(selected, self.read)
        receipt = dict(
            archive_sha256=self.expected,
            project=self.doc["project"],
            revision=self.doc["revision"],
            editor=self.doc["editor"],
            release=self.doc["release"],
            models={k: self.prefix + self.models[k]["directory"] for k in selected},
            files={self.prefix + p: self.doc["files"][p]["sha256"] for p in paths},
        )
        if self.credits:
            receipt["files"]["CREDITS.md"] = sha(self.credits)
        with create(target) as stage:
            for path in sorted(paths):
                out = stage / self.prefix / path
                out.parent.mkdir(parents=True, exist_ok=True)
                with out.open("xb") as f:
                    f.write(self.read(path))
            if self.credits:
                (stage / "CREDITS.md").write_bytes(self.credits)
            (stage / "selection.json").write_text(
                json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            require(parse((stage / "selection.json").read_bytes()) == receipt, "Receipt changed")
            for path, h in receipt["files"].items():
                require(sha((stage / path).read_bytes()) == h, "Copy mismatch " + path)
            require(
                self.dependencies(selected, lambda p: file_bytes(stage / self.prefix, p)) == paths,
                "Bindings changed",
            )
        return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("sha256", help="Full ZIP SHA-256 from the project's delivery record")
    parser.add_argument("project", choices=("Next", "Columbia", "Penn", "Chicago", "Skybridge"))
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("assets", nargs="*", help="Exact names from models.csv")
    parser.add_argument("--list", action="store_true", help="Show available asset names without extracting")
    args = parser.parse_args()
    if args.list and (args.output or args.assets) or not args.list and not (args.output and args.assets):
        parser.error("Use --list or provide an unused directory followed by one or more asset names")
    try:
        with open_project(args.zip, args.sha256, args.project) as project:
            if args.list:
                for name, row in project.models.items():
                    print(name, row["kind"], row["directory"], sep="\t")
            else:
                record = project.extract(args.assets, args.output)
                print(len(record["files"]), "files plus selection.json in", args.output)
                print("Keep the Ready folder tree. Editor untested. Release not approved.")
    except (BadZipFile, KeyError, OSError, ValueError, TypeError, csv.Error) as e:
        parser.exit(1, f"Cannot select assets: {e}\n")


if __name__ == "__main__":
    main()
