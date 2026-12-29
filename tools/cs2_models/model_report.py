"""Emit portable Chinese inspection pages from independently reopened on-disk records."""

import argparse
import csv
from collections import Counter
import json
from pathlib import Path
from pack import require, parse, sha, check_name
import lod_costs
from scope import validate_scope
from pipeline import tier
from measures import LEVELS, measurements, WINDOW_COLUMNS, SHEET_COLUMNS

NAMES = {
    "Next": "哥大 Next",
    "Columbia": "哥伦比亚大学",
    "Penn": "宾夕法尼亚大学",
    "Chicago": "芝加哥大学",
    "Skybridge": "人行天桥",
}
LABEL = {"building": "建筑", "bridge": "天桥", "prop": "独立道具"}
ACTION = {
    "restore_chapel_oculus": "移开遮住入口圆窗的屋面端盖，恢复中景石框及远景窗面",
    "remove_enclosed_lod2_windows": "移除封闭实体内部的远景窗面，保留其余房间的坐标和朝向",
    "extended_views": "按补充视角复查并修整同向重叠面",
    "trim_end_strip": "沿相邻面边界裁去窄条，保留原 UV 分区和远景面数",
    "retriangulate_glass_caps": "保持玻璃顶点与轮廓，重排薄边三角面以稳定导入后的 UV",
    "restore_BondSwiftCloister_far": "复用近景拱肋，按两侧石窗截面烘焙独立镂空图，保持中央通道贯通",
    "restore_CobbGate_far": "恢复角塔、山墙和檐部线脚",
    "restore_HutchinsonCommons_far": "接合四座塔顶，恢复山墙、扶壁和檐口",
    "restore_KellyHall_far": "恢复两端五层窗洞侧壁",
    "restore_GreenHall_far": "恢复两端窗洞侧壁、角柱和山墙内坡",
    "restore_dining_far": "合并同一窗墙的远景背板，按近景位置恢复餐厅立柱和窗框，保持开放端通透",
    "restore_mid_relief": "从近景找回中景缺失的立柱、檐口或拉索，复查多角度轮廓",
    "partition_body_finishes": "裁去同向表面重叠的部分，复核轮廓和窗后遮挡",
    "landing_joint": "让远景台阶顶面与平台沿边相接，保留原贴图和面数",
    "retile_far_roof": "让远景屋顶四块盖板沿边接合，保留穹顶",
    "align_fbx_basis": "统一 FBX 的单位和物体变换，复核实际位置、法线、三角形与 UV",
    "join_glass_solids": "清除相邻玻璃内部重面，保留原厚度并复核外轮廓",
    "partition_window_layers": "裁去同面重叠的窗片，保留未遮住的部分",
    "upright_library_bays": "按原房间编号重排底层 46 个窗位，让贴图向上",
    "trim_room_footprints": "按近景房间贴图边界裁剪远景窗片",
    "align_facade_panes": "按近景房间坐标校正远景窗片，复核背墙和前方遮挡",
    "align_dormer_reveal": "对齐老虎窗上下两段，修复背板遮住下半窗的问题",
    "split_window_normal_fan": "在原有 UV 接缝拆开共用窗角，保留全部窗面和角点法线",
    "remove_body_fragments": "剔除高小于 0.01 毫米且影响 Blender 法线的主体碎面",
    "bridge_surfaces": "保留主模型可见面，在原始面数预算内补回立柱与栏杆",
    "fitted_foliage": "在原有包围盒内重做封闭的灌木体块",
    "post_rows_junction": "在共享贴图的空白区加入转角桥栏杆",
    "post_rows_ramp": "在远景贴图中保留折返坡道两种栏杆间距",
    "architectural_cutout_BondSwiftCloister": "保留拱洞、窗饰与尖顶的远景镂空",
    "architectural_cutout_BoothHarperCenter": "重建门阶和桁架的远景投影",
    "architectural_cutout_MitchellTower": "按近景恢复塔顶垛口与扶壁",
    "hall_relief_NA_KentHall_8x4": "从近景重做肯特楼远景和沿街立面",
    "hall_relief_NA_PhilosophyHall_6x4": "从近景重做哲学楼远景和窗间墙",
    "reuse_main_windows": "用近景窗格替换极窄碎片并复核窗后遮挡",
    "remove_window_fragments": "清除高度小于 0.01 毫米的窗面切分残片",
    "tower_arch_projection": "将塔楼拱窗投影到远景贴图",
    "stadium_track_arch_posts": "烘焙跑道、拱券与柱列，并核验透明镂空",
    "merlon_strip": "烘焙垛口并逐像素核对间隙",
    "reserialize_7500": "写入 FBX 7500 二进制结构",
    "remove_preview_links": "移除外部预览贴图引用",
    "align_names_and_material": "统一模型、网格及材质名称",
    "closed_glass": "保留玻璃外表面并加厚封边",
    "flat_swatch_uv": "展开单点 UV 并分配材质色块",
    "native_room_uv": "修复窗格 UV，保留房间编号",
    "metric_shader_uv": "按模型表面比例展开玻璃、草地或水面 UV",
    "align_shading_normals": "校正无效或反向的着色法线",
    "align_corner_normals": "校正背向所在三角形的角点法线，并同步已有切线与副切线",
    "update_tangent_basis": "按新 UV 更新切线与副切线",
    "restore_tangent_pairs": "由当前面的 UV 和角点法线补齐零长度切线及副切线",
    "remove_matching_duplicates": "移除同向重复面，保留反面",
    "recessed_window_support": "补入内退的暗色窗背板",
    "lod_selection": "按轮廓和窗后支撑筛选三角形",
    "derive_mid_from_main_atlas": "从近景派生共图中景",
    "split_quads": "按对角线拆分四边形，复核逐角 UV 和法线",
    "far_retopology": "重构远景网格并复查轮廓与窗后遮挡",
    "chapel_retopology": "重建塔尖、柱廊、檐带与饰章",
    "reconstruct_forward_normal_z": "从原切线法线的红绿通道重建朝外的蓝通道",
    "clip_invalid_normal_xy": "将超出单位圆的异常法线分量按比例缩回",
    "neutralize_black_normal_padding": "修正纯黑法线填充",
    "clear_unused_blue": "将材质遮罩保留蓝通道置零",
    "no_authored_snow_removal": "补入零值除雪通道",
    "retain_strongest_paint_channel": "保留最强的涂色通道",
    "filter_far_to_1024": "按贴图用途重采样远景图",
    "replicate_native_texels_to_512": "复制原像素补齐贴图尺寸",
    "reserve_swatch_tiles": "在无采样区域补入对应色块",
    "neutral_control_rgba_zero": "生成无涂色、无除雪效果的遮罩",
}
MESSAGES = {
    "grade": "模型未跨过地面标高，需核对摆放高度。",
    "foundation": "地面标高附近有朝下的底面，需检查坡地和地基显示。",
    "pivot_mismatch": "各网格轴心不一致。",
    "named_lot_overhang": "实际外沿超过名称标注的居中地块，需检查悬挑或调整摆放。",
    "building_lod1": "中景主体尚未低于近景的一半。",
    "building_lod2": "远景主体仍高于 500 个三角形。",
}


def observation(note, assessment):
    if note in MESSAGES:
        return MESSAGES[note]
    key, _, tier_name = note.rpartition("_")
    if tier_name not in LEVELS:
        return note
    stage = LEVELS[tier_name]
    window = assessment["windows"].get(tier_name, {})
    if key == "assembly_silhouette":
        value = assessment["assembly_silhouettes"][tier_name]["min_iou"]
        return f"{stage}含子网格的最小轮廓交并比为 {value:.1%}，需检查分档切换。"
    if key == "window_front_gaps":
        return f"{stage}有 {window['probes'] - window['front_within_3m']:,} 个采样点未在 3 米内找到朝向窗户的遮挡面。"
    if key == "window_recess":
        reg = window["mapping"]["registration"]
        return f"{stage}所用房间编号与近景一致，重合区域沿窗面法线最大偏移 {reg['max_offset_m']:.3f} 米，需检查进深变化。"
    if key == "silhouette":
        value = assessment["body_silhouettes"][tier_name]["min_iou"]
        return f"{stage}与近景的主体轮廓最小交并比为 {value:.1%}，需看切换效果。"
    if key == "window_mapping":
        return f"{stage}窗面与近景的室内贴图范围不同，需检查房间映射。"
    if key == "deep_window_rays":
        return f"{stage}有 {window['hits'] - window['within_3m']:,} 条窗后射线命中距离异常。"
    if key == "open_window_rays":
        return f"{stage}有 {window['probes'] - window['hits']:,} 条窗后射线未命中主体。"
    if key == "window_backfaces":
        return f"{stage}有 {window['backfaces']:,} / {window['probes']:,} 条窗后射线先命中背面。其中的窗框交界需抽查，3 米内有正向遮挡的采样点共 {window['front_within_3m']:,} 个。"
    if key == "normal_samples":
        amount = assessment["normal_maps"][tier_name]["inside_uv"]
        return f"{stage}有 {amount:,} 个实际覆盖的法线贴图像素蓝值低于 128，需核对烘焙方向。"
    return note


def record(project, info, assessment, revision, measured):
    name = info["asset"]
    directory = check_name(info["directory"])
    kind = info["kind"]
    meshes = info["meshes"]
    textures = {v["path"]: v for v in info["textures"].values()}
    changes = Counter(tag for d in [*meshes.values(), *textures.values()] for tag in d["changes"])
    edits = [
        ("将窗洞及石材细节写入四栋联排楼共用的远景贴图" if k.startswith("quadrangle_") else ACTION.get(k, k))
        + (" × " + str(v) if v > 1 else "")
        for k, v in changes.most_common()
    ]
    if name in (
        "SkybridgeL12x10_CornerJunction",
        "SkybridgeT24x10_CornerJunction",
        "NA_SkybridgeFoldedRamp_14m",
    ):
        edits.append("逐列核对栏杆与原始立柱位置，灯具原点沿用安放清单")
    if info.get("explicit_far_sharing"):
        edits.append("核对远景 UV 后显式共用贴图")
    special = []
    if changes["restore_chapel_oculus"]:
        special.append(
            "入口圆窗原来藏在屋面端盖后。三档均保留近景房间 UV 和 18 个圆窗三角形。请从入口正面与斜上方核对石框及夜景。"
        )
    if changes["remove_enclosed_lod2_windows"]:
        cut = meshes[name + "_LOD2_Win"]["details"]["remove_enclosed_lod2_windows"]
        special.append(
            f"远景窗面从 {cut['original']:,} 片减至 {cut['retained']:,} 片。原位和单精度下，删去的 {cut['removed']:,} 片均完全位于不透明封闭构件内部。"
        )
    if changes["align_corner_normals"]:
        fixes = [r["details"]["corner_normals"] for r in meshes.values() if "corner_normals" in r["details"]]
        special.append(
            f"修正 {sum(r['negative'] for r in fixes):,} 个朝内角点。已复查 Blender 导入结果，仍须在游戏里转动光源检查明暗过渡。"
        )
    if changes["restore_tangent_pairs"]:
        special.append("补齐了零长度的切线和副切线。请近距离斜看法线贴图的接缝与高光。")
    if "StPaulsChapelTrial" in name:
        special.append("教堂与灯具、地面分别管理。两份同名教堂来自不同仓库，导入时只选一份。")
    if project == "Skybridge":
        special.append("此处显示独立文件。天桥组装按安放清单计算重复道具。")
    has_alpha = any(
        (q["after"] or {}).get("clipped") and q["path"].endswith("_BaseColor.png") for q in textures.values()
    )
    if has_alpha:
        special.append("基础色含透明像素。离线检查按 50% 阈值核对原图，需在游戏内看远景过滤与阴影。")
    flags = list(dict.fromkeys(info["review"]))
    notes = assessment["observations"].copy()
    alerts = [observation(n, assessment) for n in flags if not n.endswith(":lod_budget")]
    warnings = [observation(n, assessment) for n in notes]
    if any(n.startswith("window_front_gaps") for n in notes):
        flags.append("window_support")
    if any(v["unseen"] for v in measured["panes"]):
        notes.append("window_foreground")
        warnings.append(
            "部分窗面在正面与 10 个斜向视角均被近处构件遮挡。请检查檐口和窗框交界，采样范围详见测量记录。"
        )
    if any(v["noExterior"] for v in measured["panes"]):
        notes.append("window_exterior")
        warnings.append("部分受挡窗面未找到通达模型外部的完整视线。采样会把背面也计入遮挡，需在游戏中核对。")
    if has_alpha:
        notes.append("alpha_filter")
    if any((v["inPlane"] or 0) > 0.003 for v in measured["panes"]):
        notes.append("window_lateral")
        warnings.append("同一房间贴图在不同精度下对应的窗面位置有横向变化，切换时需核对贴图接缝。")
    if any(v["coverage"] is not None and v["coverage"] < 0.99 for v in measured["panes"]):
        notes.append("room_partial")
        warnings.append("个别窗片只有部分 UV 区域与近景相交，最小覆盖率见窗面测量。")
    if name == "RGGWest":
        special.append("近景有窗片位于高墙柱内。三维复核可隐藏主体查看位置，进编辑器时要对照远景核实显隐。")
    if name == "WoodlawnResidential":
        special.append("部分窗片位于实墙背后，需对照外立面检查显隐。暂保留源文件的砌体和窗位。")
    if name in ("WoodlawnDining", "KellyHall"):
        special.append("相邻墙体按组合场景留空。请同时检查单栋端面及组合预览中的接缝。")
    if name == "RegensteinLibrary":
        special.append("保留远景的侧向窗位偏移。按近景平移的试验使部分窗片失去背墙。")
    if name == "RatnerAthletics":
        special.append("弧形屋顶下的高窗沿远景轮廓布置。抬回近景高度时，部分窗片会离开背墙。")
    if name == "CatheyDining":
        special.append("入口保留两片 12 毫米玻璃及 36 毫米间隙，弧形幕墙内侧按相邻面转角连续连接。")
    if name == "MidwayStudios":
        special.append("远景恢复屋顶采光带、内墙和入口雨篷。与 Taft House 相邻的一侧按源场景留空。")
    if name == "MitchellTower":
        special.append("原远景只保留了悬空顶盖。按近景重新连接塔顶垛口，修复前后轮廓会有变化。")
    if name == "NA_FranklinField_28x25" or "FranklinField" in name:
        special.append("体育场按整体尺度同时检查固定 15 厘米和半像素的深度差，近看仍应使用主模型。")
    status = "review" if flags else "inspect" if notes else "checked"
    tags = []
    components = lod_costs.breakdown(info)
    if info["total"][2] > 2 * info["body"][2]:
        tags.append("extras")
    if any("building_lod" in x for x in flags):
        tags.append("budget")
    if any("window" in x or "room" in x or "_Win" in x for x in flags + notes):
        tags.append("window")
    if has_alpha or any("normal_" in x or "mask" in x or "atlas" in x or "alpha" in x for x in flags + notes):
        tags.append("material")
    if any(x in ("grade", "foundation", "named_lot_overhang", "pivot_mismatch") for x in notes):
        tags.append("lot")
    if any("silhouette" in x for x in notes):
        tags.append("shape")
    pl = assessment.get("placement", {})
    dims = pl.get("envelope_m", meshes[name]["after"]["dimensions_m"])
    suffixes = ("", "_LOD1", "_LOD2")
    sides = [info["textures"][name + s + "_BaseColor.png"]["after"]["side"] for s in suffixes]
    return dict(
        id=project + "/" + name,
        p=project,
        project=NAMES[project],
        asset=name,
        dir=directory,
        kind=kind,
        type=LABEL[kind],
        status=status,
        tags=tags,
        alerts=alerts,
        notes=warnings,
        edits=edits,
        special=special,
        size=[round(x, 2) for x in dims],
        lot=pl.get("min_centered_cells"),
        named=pl.get("named_cells"),
        before=info["original_body"],
        body=info["body"],
        allBefore=info["original_total"],
        all=info["total"],
        lodParts=components,
        count=len(meshes),
        maps=len(textures),
        sides=sides,
        revision=revision,
        sub=[
            sorted(
                {
                    k.removeprefix(name).removeprefix(s).lstrip("_")
                    for k in meshes
                    if k != name + s and tier(k) == i
                }
            )
            for i, s in enumerate(suffixes)
        ],
        flags=flags,
        observations=notes,
        hasAlpha=bool(has_alpha),
        **measured,
        windows=[
            dict(
                stage=LEVELS[t],
                probes=m["probes"],
                covered=m["front_within_3m"],
                depth=m["front_max_depth_m"],
            )
            for t, m in assessment["windows"].items()
        ],
        shapes=[
            dict(stage=LEVELS[t], iou=m["min_iou"]) for t, m in assessment["assembly_silhouettes"].items()
        ],
    )


def model_rows(models):
    headers = [
        "project",
        "asset",
        "kind",
        "directory",
        "source_revision",
        "status",
        "FBX_count",
        "physical_maps_used",
    ]
    for field in (
        "before_body",
        "body",
        "before_including_submeshes",
        "including_submeshes",
        "basecolor_side",
    ):
        headers.extend(field + "_" + k for k in LEVELS)
    headers += [
        "width_m",
        "height_m",
        "depth_m",
        "minimum_centered_lot",
        "flags",
        "observations",
        "edits",
        "editor",
        "release",
    ]
    csv_rows = [headers]
    for m in models:
        row = [
            m["p"],
            m["asset"],
            m["kind"],
            m["dir"],
            m["revision"],
            m["status"],
            m["count"],
            m["maps"],
            *m["before"],
            *m["body"],
            *m["allBefore"],
            *m["all"],
            *m["sides"],
            *m["size"],
            "x".join(map(str, m["lot"] or [])),
            "|".join(m["flags"]),
            "|".join(m["observations"]),
            " / ".join(m["edits"]),
            "untested",
            "not approved",
        ]
        require(len(row) == len(headers), m["id"])
        csv_rows.append(row)
    return csv_rows


def csv_file(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        wr = csv.writer(fp, lineterminator="\n")
        for row in rows:
            require(
                not any(isinstance(v, str) and v.startswith(("=", "+", "-", "@")) for v in row),
                "Formula-like cell",
            )
            wr.writerow(row)


def readback(evidence, build, output):
    check = parse((evidence / "blender-readback.json").read_bytes())
    expected = {k: v for k, v in output.items() if k.endswith(".fbx")}
    require(
        check["complete"] is True
        and check["project"] == build["project"]
        and check["stage"] == "readback"
        and not check["failures"]
        and not check["pending"]
        and check["revision"] == build["revision"]
        and {k: v["sha256"] for k, v in check["paths"].items()} == expected,
        "Blender file set mismatch",
    )
    result = check["results"]
    require(
        set(result) == set(expected.values())
        and all(
            "error" not in d
            and d["changed_normals_1deg"] == 0
            and type(d.get("min_corner_face_cos")) in (float, int)
            and 0 < d["min_corner_face_cos"] <= 1.0 + 1e-9
            for d in result.values()
        ),
        "Stale or incomplete Blender validation",
    )
    return {k: result[v] for k, v in expected.items()}


def collect_groups(home, build):
    project = build["project"]
    evidence = parse((home / project / "assemblies.json").read_bytes())
    require(evidence["revision"] == build["revision"], "Assembly revision")
    rows = [
        [
            "group",
            "scene",
            "scene_sha256",
            "asset",
            "yaw_degrees_y",
            "shift_x_m",
            "shift_y_m",
            "shift_z_m",
            "source_vertices",
            "matched_within_1mm",
            "max_bounds_delta_m",
            "group_common_origin",
            "placement_check",
            "shader_matches",
            "p95_error_m",
            "max_error_m",
            "surface_matched_within_1mm",
            "surface_gap_bound_m",
            "vertex_review",
            "bounds_review",
            "alternative_placement",
            "original_preference",
        ]
    ]
    groups = {}
    studies = [
        [
            "group",
            "scene",
            "sha256",
            "selected",
            "lineage_preference",
            "all_within_1mm",
            "members",
            "source_points",
            "surface_outliers_1mm",
            "max_surface_gap_bound_m",
            "bounds_review",
        ]
    ]
    if project in ("Chicago", "Skybridge"):
        require(
            evidence["build_sha256"] == sha((home / project / "build.json").read_bytes()),
            "Mismatched assemblies",
        )
    for key, g in evidence["groups"].items():
        require(
            set(g["images"]) == {f"Group-{key}-{j}{s}.webp" for j in range(3) for s in "AB"},
            "Assembly previews",
        )
        for n, h in g["images"].items():
            require(sha((home / "assemblies" / check_name(n)).read_bytes()) == h, "Stale assembly image")
        common = dict(label=key, project=project, shapes=g["silhouettes"])
        if project == "Skybridge":
            members = {}
            for r in g["instances"]:
                a = r["asset"]
                require(a in build["families"], a)
                members.setdefault(a, []).append(r)
            groups[key] = dict(**common, members=members, attachments=len(g["instances"]) - 1)
            continue
        for trial in [g, *g["other_studies"]]:
            entries = list(trial["members"].values())
            studies.append(
                [
                    key,
                    trial["scene"],
                    trial["sha256"],
                    trial is g,
                    trial["sha256"] == g["lineage_preference"],
                    trial["compatible"],
                    len(entries),
                    sum(m["points"] for m in entries),
                    sum(m["points"] - m["surface_matched"] for m in entries),
                    max(m["surface_gap_bound_m"] for m in entries),
                    trial["bounds_review"],
                ]
            )
        for a, r in g["members"].items():
            require(a in build["families"], a)
            rows.append(
                [
                    key,
                    g["scene"],
                    g["sha256"],
                    a,
                    r["quarter_turns"] * 90,
                    *r["offset_m"],
                    r["points"],
                    r["matched"],
                    r["bounds_error_m"],
                    g["common_origin"],
                    "matched" if r["compatible"] else "inspect",
                    r["shader_matches"],
                    r["p95_error_m"],
                    r["max_error_m"],
                    r["surface_matched"],
                    r["surface_gap_bound_m"],
                    r["vertex_review"],
                    r["bounds_review"],
                    g["alternative_placement"],
                    g["lineage_preference"] == g["sha256"],
                ]
            )
        groups[key] = dict(
            **common,
            scene=g["scene"],
            compatible=g["compatible"],
            members=g["members"],
            common=g["common_origin"],
            versions=1 + len(g["other_studies"]),
            preferred=g["lineage_preference"] == g["sha256"],
            alternative=g["alternative_placement"],
        )
    if project == "Chicago":
        require(len(groups) == 18 and len(studies) == 54, "Chicago group revision count")
        csv_file(home / "placements.csv", rows)
        csv_file(home / "placement-studies.csv", studies)
        from assembly_offsets import COLUMNS

        residuals = evidence["residuals"]
        require(
            sum(
                member["points"] - member["surface_matched"]
                for group in evidence["groups"].values()
                for member in group["members"].values()
            )
            == len(residuals),
            "Incomplete assembly residuals",
        )
        csv_file(home / "assembly-residuals.csv", [COLUMNS, *residuals])
    else:
        require(
            sha((home / project / "assembly-placement.json").read_bytes()) == evidence["placement_sha256"]
            and len(groups) == 11
            and sum(v["attachments"] for v in groups.values()) == 88,
            "Stale bridge placement record",
        )
    from assembly_export import reviewed, summary

    book = reviewed(home / project)
    require(set(book["groups"]) == set(groups), "Incomplete joint reports")
    if project == "Chicago":
        table, _ = summary(book)
        csv_file(home / "assembly-joins.csv", table)
        for key, g in book["groups"].items():
            hits = [v for v in g["layers"].values() if v["edits"]]
            if hits:
                groups[key]["joint"] = dict(
                    tiers=len(hits),
                    samples=sum(len(v["samples"]) for v in hits),
                    before=sum(v["before"]["conflict"] for v in hits),
                    after=sum(v["after"]["conflict"] for v in hits),
                    bodies=sum(len(v["edits"]) for v in hits),
                )
    return groups


def compile_report(home, projects, with_orbit=False, finishes=None, with_contours=False):
    import site_tables
    from texture_bindings import BINDING_COLUMNS, inventory

    sites = site_tables.site_models(home, projects)
    finish_table = []
    if finishes:
        from finish_audit import HEAD, finish_rows
        from surface_edits import validate as validate_finishes

        from perspective_audit import HEAD as PERSPECTIVES, perspective_rows

        finish_table.append(HEAD)
        perspective_table = [PERSPECTIVES]
    models = []
    binding_rows = [BINDING_COLUMNS]
    groups = {}
    files = [["project", "asset", "path", "source_path", "source_sha256", "output_sha256", "actions"]]
    counts = {}
    omitted = []
    windows = [WINDOW_COLUMNS]
    sheets = [SHEET_COLUMNS]
    missing = [["project", "asset", "source_revision", "path", "sha256", "state"]]
    for project in projects:
        root = home / project
        build = parse((root / "build.json").read_bytes())
        require(build["project"] == project, project)
        expected = validate_scope(root, build)
        if finishes:
            validate_finishes(build)
            report = parse((finishes / (project + ".json")).read_bytes())
            samples = finish_rows(build, report)[1:]
            finish_table.extend(samples)
            lookup = {row[1]: row for row in samples}
            placement_snapshot = (
                (root / "assemblies.json").read_bytes() if project in ("Chicago", "Skybridge") else None
            )
            extended = perspective_rows(build, report["perspectives"], placement_snapshot)[1:]
            perspective_table.extend(extended)
            extra = {row[1]: row for row in extended}
        for name, row in build["withheld"].items():
            omitted.append(dict(p=project, name=name, count=len(row["missing"])))
            for path, h in sorted(row["files"].items()):
                missing.append(
                    [
                        project,
                        name,
                        build["revision"],
                        path,
                        h,
                        "missing" if path in row["missing"] else "present_withheld",
                    ]
                )
        evidence = parse((root / "assessment.json").read_bytes())
        output = parse((root / "output_sha256.json").read_bytes())
        require(set(evidence) == set(build["families"]), project)
        actual = home / "Ready" / project
        require(
            {f.relative_to(actual).as_posix() for f in actual.rglob("*") if f.is_file()} == set(output),
            project,
        )
        for n, h in output.items():
            require(sha((actual / check_name(n)).read_bytes()) == h, n)
        previews = home / "previews" / project
        for folder in (home / "originals" / project, previews):
            images = parse((folder / "images.json").read_bytes())
            require(
                set(images) == {f"{a}-{i}{s}.webp" for a in evidence for i in range(3) for s in "AB"},
                "Missing views " + project,
            )
            for n, h in images.items():
                require(sha((folder / check_name(n)).read_bytes()) == h, n)
        counts[project] = dict(
            assets=len(evidence),
            files=len(output),
            fbx=sum(n.endswith(".fbx") for n in output),
            png=sum(n.endswith(".png") for n in output),
        )
        checked = readback(root, build, output)
        measured = measurements(root, build, evidence, checked, windows, sheets)
        if project in ("Chicago", "Skybridge"):
            selected = collect_groups(home, build)
            require(not groups.keys() & selected.keys(), "Group key clash")
            groups.update(selected)
        accounted = set()
        for name, info in build["families"].items():
            item = record(project, info, evidence[name], build["revision"], measured[name])
            cfg = parse((actual / check_name(info["directory"]) / "settings.json").read_bytes())
            rows, item["outsideMaps"] = inventory(project, info, cfg, output)
            binding_rows.extend(rows)
            if finishes:
                item["finishes"] = []
                for step, label in zip(("", "_LOD1", "_LOD2"), ("近景", "中景", "远景")):
                    row = lookup[name + step]
                    angles = extra[name + step]
                    item["finishes"].append(
                        dict(
                            level=label,
                            changed=bool(row[4]),
                            pairs=row[5],
                            before=row[6],
                            after=row[7],
                            views=row[10],
                            extra=row[11],
                            depth=row[14],
                            iou=row[13],
                            rays=row[15],
                            supplement=angles[4],
                            supplementalBefore=angles[5],
                            supplementalAfter=angles[6],
                            placements=angles[7],
                            groupViews=angles[8],
                            placedBefore=angles[9],
                            placedAfter=angles[10],
                            comparisons=angles[11],
                            maxChange=angles[12],
                        )
                    )
            if item["kind"] == "building":
                item["plot"] = site_tables.projection(actual, info, evidence[name]["placement"])
            models.append(item)
            folder = info["directory"]
            modified = {f"{folder}/{n}.fbx": v for n, v in info["meshes"].items()}
            modified.update({v["path"]: v for v in info["textures"].values()})
            settings = folder + "/settings.json"
            modified[settings] = {
                "input_sha256": expected["expected"][settings],
                "output_sha256": info["settings_sha256"],
                "changes": ["resolve_texture_bindings"]
                if expected["expected"][settings] != info["settings_sha256"]
                else [],
            }
            for path, detail in modified.items():
                require(detail["output_sha256"] == output[path], path)
                source_path = detail.get("input_path", path)
                require(detail["input_sha256"] == expected["expected"].get(source_path), path)
                if path not in accounted:
                    files.append(
                        [
                            project,
                            name,
                            path,
                            source_path if detail["input_sha256"] else "",
                            detail["input_sha256"] or "",
                            output[path],
                            "|".join(detail["changes"]),
                        ]
                    )
                    accounted.add(path)
        require(accounted == set(output), project)
    site_tables.export(home, models, sites, csv_file)
    if with_orbit:
        from orbit_integrity import attach

        attach(home, projects, models, groups)
    models.sort(
        key=lambda r: (
            r["p"] != "Next",
            {"review": 0, "inspect": 1, "checked": 2}[r["status"]],
            r["p"],
            r["asset"],
        )
    )
    if with_contours:
        from contours import attach as outline_rows

        csv_file(home / "contours.csv", outline_rows(home, projects, models))
    csv_rows = model_rows(models)
    for rows in (windows, sheets):
        require(all(len(row) == len(rows[0]) for row in rows), "Incomplete measurement row")
    csv_file(home / "windows.csv", windows)
    csv_file(home / "surfaces.csv", sheets)
    csv_file(home / "models.csv", csv_rows)
    csv_file(home / "lod-costs.csv", lod_costs.export(models))
    csv_file(home / "checks.csv", files)
    csv_file(home / "texture-bindings.csv", binding_rows)
    csv_file(home / "missing.csv", missing)
    precision_path = home / "precision.csv"
    numeric = precision_path.is_file()
    if numeric:
        from precision_table import verify_table

        targets = {(r[0], "", r[2]): r[5] for r in files[1:] if r[2].endswith(".fbx")}
        if "Chicago" in projects:
            edits = parse((home / "Chicago/assembly-joins.json").read_bytes())["groups"]
            for key, g in edits.items():
                for tier_record in g["layers"].values():
                    for edit in tier_record["edits"].values():
                        targets[("Chicago", key, edit["path"])] = edit["after"]
        with precision_path.open("r", encoding="utf-8-sig", newline="") as stream:
            precise_rows = list(csv.DictReader(stream))
            verify_table(precise_rows, targets)
        from normal_table import verify_table as verify_normals, compare_counts

        with (home / "normals.csv").open("r", encoding="utf-8-sig", newline="") as stream:
            normal_rows = list(csv.DictReader(stream))
            verify_normals(normal_rows, targets)
            compare_counts(normal_rows, precise_rows)
        from point_review import attach as point_table

        csv_file(home / "point-averaging.csv", point_table(home, projects, normal_rows, models))
    # The risk study adds per-model watch notes. Sign the same notes that the viewer will show.
    from editor_trials import checklist

    csv_file(home / "editor-trials.csv", checklist(home, models, groups, sites))
    if finishes:
        require(len(finish_table) == len(models) * 3 + 1, "Missing bodies")
        csv_file(home / "finishes.csv", finish_table)
        require(len(perspective_table) == len(finish_table), "Missing perspective coverage")
        csv_file(home / "perspectives.csv", perspective_table)
    source = dict(
        projects={p: NAMES[p] for p in projects},
        counts=counts,
        models=models,
        omitted=omitted,
        groups=groups,
        hasSites=bool(sites),
        hasFinishes=bool(finishes),
        hasContours=with_contours,
        hasPrecision=numeric,
    )
    raw = json.dumps(source, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8-sig")
    script = Path(__file__).with_name("controls.js").read_text(encoding="utf-8-sig")
    require("</script" not in script.lower(), "Embedded script termination")
    template = template.replace(
        '<script src="report-inline-source.js"></script>', "<script>" + script + "</script>"
    )
    require(template.count("__MODEL_DATA__") == 1, "Page template")
    (home / "index.html").write_text(template.replace("__MODEL_DATA__", raw), encoding="utf-8")
    print("records", len(models), "output files", len(files) - 1, counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("home", type=Path)
    p.add_argument("projects", nargs="*", default=list(NAMES))
    p.add_argument("--finishes", type=Path, help="Verified per-project surface measurements")
    p.add_argument(
        "--with-contours", action="store_true", help="Require measured body and assembly silhouette masks"
    )
    p.add_argument("--with-orbit", action="store_true", help="Require verified offline 3D pages")
    args = p.parse_args()
    compile_report(args.home, args.projects, args.with_orbit, args.finishes, args.with_contours)
