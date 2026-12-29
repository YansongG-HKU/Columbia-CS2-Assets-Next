"""Bind a blank Editor trial checklist to the same inventories as the offline viewer."""

from pack import sha, require

TESTS = "flat_day flat_night slope_day slope_night lod_out lod_in collision save_reload".split()
EVIDENCE = "editor_build preset test_save evidence reviewer utc import_log".split()
HEAD = [
    "trial",
    "project",
    "asset",
    "variant",
    "location",
    "output_index_sha256",
    "context_file",
    "context_sha256",
    "watch",
    *TESTS,
    *EVIDENCE,
    "status",
]
UNTESTED = "NOT_RUN"


def focus(item):
    hints = list(item["special"])
    if item["kind"] == "building":
        hints.append("检查临街面、地基与坡地悬空。")
        floors = item.get("ground")
        if floors and len({bool(t["down"]) for t in floors.values()}) > 1:
            hints.append("部分距离档没有零标高朝下底面。对照 ground.csv 检查坡地切档。")
        if floors and any(t["wideDown"] and not t["down"] for t in floors.values()):
            hints.append("底面识别对零标高容差敏感，核对游戏中的地基生成。")
    if (item.get("plot") or {}).get("edges"):
        dims = " × ".join(map(str, item["plot"]["allTiers"]["centered"]))
        hints.append("核对 lot-edges.csv 标高，按原点包络三个距离档至少 " + dims + " 格。")
    if item["kind"] == "prop":
        hints.append("检查尺度、朝向、底座接地与阴影。")
    if item["kind"] == "bridge":
        hints.append("检查通行净空、坡度、接口和栏杆。")
    if item["windows"]:
        hints.append("近看窗片遮挡、室内透视和夜景亮度。")
    if any(item.get("windowCuts", {}).values()):
        hints.append("对照三维页蓝色交线，检查窗框、窗台和穿进室内的墙片。")
    return "".join(dict.fromkeys(hints + item["alerts"] + item["notes"]))


def checklist(home, models, groups, sites):
    checkpoints = {}
    rows = [HEAD]
    ids = set()

    def stamp(rel):
        if rel not in checkpoints:
            checkpoints[rel] = sha((home / rel).read_bytes())
        return checkpoints[rel]

    def add(project, name, variant, path, context, watch):
        key = "/".join([project, variant, name])
        require(
            key not in ids and watch and len(watch) < 30000, "Duplicate or incomplete Editor trial " + key
        )
        ids.add(key)
        rows.append(
            [
                key,
                project,
                name,
                variant,
                path,
                stamp(project + "/output_sha256.json"),
                context,
                stamp(context),
                watch,
                *[UNTESTED] * len(TESTS),
                *[""] * len(EVIDENCE),
                UNTESTED,
            ]
        )

    index = {m["id"]: m for m in models}
    require(len(index) == len(models), "Non-unique model trial")
    added = set()
    for m in models:
        p = m["p"]
        add(p, m["asset"], "single", "Ready/" + p + "/" + m["dir"], p + "/build.json", focus(m))
        if m["id"] in sites:
            site = sites[m["id"]]
            added.add(m["id"])
            if "lights" in site:
                lights = site["lights"]
                require(
                    m["kind"] == "prop"
                    and "plan" not in site
                    and isinstance(lights, list)
                    and lights
                    and all(isinstance(v, dict) and len(v.get("local", ())) == 3 for v in lights),
                    "Missing or misplaced luminaire anchors",
                )
                add(
                    p,
                    m["asset"],
                    "lights",
                    "light-anchors.csv",
                    "site-plans.json",
                    f"按局部坐标核对 {len(lights)} 个独立光源。逐档检查灯罩与发光点对齐、夜间照明和重载后位置。",
                )
            else:
                require(m["kind"] == "building" and "plan" in site, "Invalid site trial")
                add(
                    p,
                    m["asset"],
                    "site",
                    "site-plans.json",
                    "site-plans.json",
                    "按场地记录逐项检查入口、地面层、独立灯位和建筑净距，分开记录日夜表现。",
                )
    require(added == set(sites), "Missing site")
    for name, g in sorted(groups.items()):
        p = g["project"]
        require(
            p in ("Skybridge", "Chicago")
            and g["members"]
            and all(p + "/" + k in index for k in g["members"]),
            "Unknown assembly member",
        )
        if p == "Skybridge":
            location = "Skybridge/assembly-placement.json"
            watch = "按坐标摆放全部组件，确认坡道与桥面连续、净空足够，逐档检查挂件和灯光。"
        else:
            location = "placements.csv"
            watch = "用独立件和给定姿态检查接缝、共墙、空隙、窗位和视距变化。"
            if not g["compatible"]:
                watch += "场景存在贴合偏差，逐点对照偏差表。"
        add(p, name, "assembled", location, p + "/assemblies.json", watch)
        if g.get("joint"):
            require(p == "Chicago", "Invalid variant")
            add(
                p,
                name,
                "joined",
                "records/Chicago/QA/assembly-ready.zip",
                p + "/assembly-joins.json",
                "在单独工程选此组合的替换版。保持坐标和视角一致，对照原组合接缝与窗框。",
            )
    require(all(len(row) == len(HEAD) for row in rows), "Editor trial columns")
    return rows


def verify(rows, home, models, groups, sites):
    wanted = checklist(home, models, groups, sites)
    require(
        len(rows) == len(wanted) - 1
        and all(
            list(r) == HEAD and list(r.values()) == item for r, item in zip(rows, wanted[1:], strict=True)
        ),
        "Trial list has omissions, stale files or filled outcomes",
    )
