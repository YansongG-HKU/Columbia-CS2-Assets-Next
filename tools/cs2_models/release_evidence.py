"""Emit a per-repository evidence set for a verified checkpoint and its portable ZIP."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from delivery import portable

from pack import parse, sha, require, check_name
from replay import verify
from scope import validate_scope
from surface_edits import validate
from measures import measurements, WINDOW_COLUMNS, SHEET_COLUMNS
from model_report import record, readback, model_rows, csv_file
from source_ledger import write as check_sources

from finish_audit import finish_rows


def evidence(home, project, quality, book):
    root = home / project
    ready = home / "Ready" / project

    def load(k):
        return parse((root / (k + ".json")).read_bytes())

    build = load("build")
    require(project == build["project"] and quality.is_dir(), "Output project mismatch")
    validate_scope(root, build)
    validate(build)
    check_sources(root, quality / "source-ledger.json", check=True)
    package = quality / "payload"
    payload = parse((package / "index.json").read_bytes())
    outputs = load("output_sha256")
    require(
        payload["project"] == project
        and payload["revision"] == build["revision"]
        and payload["withheld"] == build["withheld"]
        and {k: v["sha256"] for k, v in payload["files"].items()} == outputs,
        "Different package",
    )
    verify(payload, ready)
    for path in outputs:
        portable(ready / check_name(path))
    for path, h in payload["parts"].items():
        require(sha((package / path).read_bytes()) == h, "Missing or changed patch " + path)
    assessment = load("assessment")
    require(build["families"].keys() == assessment.keys(), "Assessment membership")
    checked = readback(root, build, outputs)
    windows = [WINDOW_COLUMNS]
    sheets = [SHEET_COLUMNS]
    measured = measurements(root, build, assessment, checked, windows, sheets)
    models = []
    for name, item in build["families"].items():
        row = record(project, item, assessment[name], build["revision"], measured[name])
        require(
            not row["flags"] and all(not m["after"]["flags"] for m in item["meshes"].values()),
            "Unresolved export checks " + name,
        )
        if item["kind"] == "building":
            body = item["body"]
            require(body[0] > body[1] * 2 and body[2] <= 500, "LOD budget " + name)
        models.append(row)
    details = parse(book.read_bytes())
    finishes = finish_rows(build, details)
    tabs = dict(models=model_rows(models), windows=windows, surfaces=sheets, finishes=finishes)
    if "perspectives" in details:
        from perspective_audit import perspective_rows

        data = (root / "assemblies.json").read_bytes() if project in ("Chicago", "Skybridge") else None
        tabs["perspectives"] = perspective_rows(build, details["perspectives"], data)
        from import_precision import report
        from precision_table import COLUMNS as numeric_header

        from normal_table import COLUMNS as orientation_header

        orientations = []
        tabs["precision"] = [numeric_header, *report(home, project, orientations)]
        tabs["normals"] = [orientation_header, *orientations]
        import lot_edges

        edges = []
        for name, item in build["families"].items():
            if item["kind"] != "building":
                continue
            result = lot_edges.survey(ready, item, assessment[name]["placement"])
            if result:
                edges.append(
                    dict(
                        p=project,
                        asset=name,
                        kind="building",
                        plot=dict(edges=result, allTiers=lot_edges.envelope(item)),
                    )
                )
        if edges:
            tabs["lot-edges"] = list(lot_edges.export(edges))
    for k, rows in tabs.items():
        require(all(len(r) == len(rows[0]) for r in rows), "CSV fields " + k)
        csv_file(quality / (k + ".csv"), rows)
    extra = {}
    from window_cull import report as cull_report

    if project in ("Next", "Columbia"):
        from oculus import ASSET, ACTION, verify_delivery as verify_oculus

        records = build["families"][ASSET]["meshes"]
        extra["chapel_oculus"] = {
            stem: dict(row["details"][ACTION], output=row["output_sha256"])
            for stem, row in records.items()
            if ACTION in row["details"]
        }
        verify_oculus(payload, extra["chapel_oculus"])
    trimmed = cull_report(build)
    if trimmed:
        extra["culled_windows"] = trimmed
    if "lot-edges" in tabs:
        extra["lot_edges"] = dict(
            table_sha256=sha((quality / "lot-edges.csv").read_bytes()),
            affected=len(edges),
            spans=len(tabs["lot-edges"]) - 1,
        )
    from backing_evidence import collect, verify_events

    events = collect(details)
    if events:
        verify_events(events, payload)
        extra["equal_depth_hits"] = events
    if "perspectives" in tabs:
        rows = tabs["perspectives"][1:]
        view_counts = Counter(r[4] for r in rows)
        extra["perspectives"] = dict(
            table_sha256=sha((quality / "perspectives.csv").read_bytes()),
            edits=sum(r[2] != r[3] for r in rows),
            supplementary_views=rows[0][4] if len(view_counts) == 1 else None,
            bodies_by_view_count=dict(sorted(view_counts.items())),
            standalone_before=sum(r[5] for r in rows),
            standalone_after=sum(r[6] for r in rows),
            placements=sum(r[7] for r in rows),
            within_member_before=sum(r[9] for r in rows),
            within_member_after=sum(r[10] for r in rows),
            comparisons=sum(r[11] or 0 for r in rows),
            max_delta_m=max(r[12] or 0 for r in rows),
        )
    if project == "Skybridge":
        d = load("assembly-audit")
        assembly = load("assemblies")
        require(
            assembly["placement_sha256"] == d["placement_sha256"]
            and assembly["build_sha256"] == sha((root / "build.json").read_bytes()),
            "Bridge report stale",
        )
        for name, key in [
            ("assembly-placement.json", "placement_sha256"),
            ("LOD-ledger.tsv", "ledger_sha256"),
        ]:
            raw = portable(root / name)
            require(sha(raw) == d[key], "Bridge placement changed")
            (quality / name).write_bytes(raw)
        extra["assemblies"] = {k: v for k, v in d.items() if k != "replacements"}
        (quality / "attachments.csv").write_bytes(portable(root / "attachments.csv").replace(b"\r\n", b"\n"))
    if project == "Chicago":
        from assembly_offsets import COLUMNS

        group = load("assemblies")
        require(group["build_sha256"] == sha((root / "build.json").read_bytes()), "Assembly data stale")
        extra["assembly_groups"] = len(group["groups"])
        extra["assembly_residuals"] = dict(Counter(i[-1] for i in group["residuals"]))
        csv_file(quality / "assembly-residuals.csv", [COLUMNS, *group["residuals"]])
        from assembly_export import publish

        extra["joints"] = publish(root, payload, ready, quality, csv_file)
    if "precision" in tabs:
        from precision_table import precision_summary

        assembly = parse((quality / "assembly-joins.json").read_bytes()) if project == "Chicago" else None
        extra["precision"] = precision_summary((quality / "precision.csv").read_bytes(), payload, assembly)
        from normal_table import summary as orientation_summary

        extra["normals"] = orientation_summary(
            (quality / "normals.csv").read_bytes(),
            payload,
            assembly,
            (quality / "precision.csv").read_bytes(),
        )
    data = dict(
        project=project,
        revision=build["revision"],
        editor="untested",
        release="not approved",
        counts=dict(Counter(row["kind"] for row in models)),
        inspection=dict(Counter(row["status"] for row in models)),
        families=len(models),
        withheld=sorted(build["withheld"]),
        files=dict(Counter(Path(k).suffix for k in outputs)),
        checked_fbx=len(checked),
        window_tiers=len(windows) - 1,
        sheet_tiers=len(sheets) - 1,
        front_support_3m=sum(r[4] for r in windows[1:]),
        window_probes=sum(r[3] for r in windows[1:]),
        bodies=len(finishes) - 1,
        body_edits=sum(r[4] for r in finishes[1:]),
        conflict_pixels_before=sum(r[6] for r in finishes[1:]),
        conflict_pixels_after=sum(r[7] for r in finishes[1:]),
        extra_camera_conflict_pixels=sum(r[11] or 0 for r in finishes[1:]),
        plan=build["body_plan"],
        index_sha256=sha((package / "index.json").read_bytes()),
        **extra,
    )
    for k in tabs:
        path = quality / (k + ".csv")
        with path.open("r", encoding="utf-8-sig", newline="") as fp:
            require(len(list(csv.reader(fp))) == len(tabs[k]), "Unreadable CSV")
        portable(path)
    (quality / "validation.json").write_text(
        json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        project,
        data["files"],
        data["body_edits"],
        data["conflict_pixels_before"],
        data["conflict_pixels_after"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("home", type=Path)
    parser.add_argument("project")
    parser.add_argument("quality", type=Path)
    parser.add_argument("book", type=Path)
    evidence(**vars(parser.parse_args()))
