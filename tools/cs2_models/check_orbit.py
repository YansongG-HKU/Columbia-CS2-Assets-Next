"""Exercise the embedded inspector locally without a server, a login or a live desktop."""

import argparse
from base64 import b64decode
from io import BytesIO
from PIL import Image, ImageChops
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import sync_playwright
from pack import parse, require


def test_page(ctx, path, screens, width, thorough):
    page = ctx.new_page()
    page.set_default_timeout(120000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("requestfailed", lambda r: errors.append(str(r.failure)))
    page.on(
        "request",
        lambda r: errors.append("network " + r.url) if r.url.startswith(("http:", "https:")) else None,
    )
    page.goto(path.resolve().as_uri(), wait_until="domcontentloaded")
    spec = parse(page.locator("#manifest").text_content().encode())
    key = spec["id"]
    assembly = spec.get("assembly")
    tag = "orbit-" + str(width) + "-" + spec["asset"] + "-" + spec["project"]

    def note(suffix):
        page.screenshot(path=str(screens / (tag + "-" + suffix + ".png")), full_page=True)

    def button(name, val):
        return page.locator(f'#{name} button[value="{val}"]')

    def ready(state, *, exercise_ground=True):
        page.locator(f"#scene[data-ready={state}],#busy.notice").wait_for(state="attached")
        require(
            page.locator("#scene").get_attribute("data-ready") == state,
            key + " " + state + " " + page.locator("#busy").inner_text(),
        )
        require(page.locator("#scene").is_visible() and not page.locator("#busy").is_visible(), key)
        require(button("source", state[0]).get_attribute("aria-pressed") == "true", "Version feedback")
        require(button("level", state[1]).get_attribute("aria-pressed") == "true", "Tier feedback")
        ground = spec.get("ground", {}).get(state)
        require(page.locator("#gradePanel").is_visible() == bool(ground), "Ground panel scope")
        if ground:
            target = page.locator("#gradeMode")
            require(f"{len(ground['down']):,} 面" in page.locator("#gradeInfo").inner_text(), "Ground count")
            require(target.locator("option").count() == 6, "Ground reference modes")
            if exercise_ground and state == "a0" and not page.locator("#outlineView").is_visible():
                target.select_option("xp")
                require(
                    "坡面标高" in page.locator("#gradeReading").inner_text() or not ground["bounds"],
                    "Slope marker",
                )
                if thorough:
                    for mode in ("xn", "zp", "zn"):
                        target.select_option(mode)
                        require("参考网格" in page.locator("#gradeReading").inner_text(), "Slope view")
                    page.locator("#gradeBottom").click()
                    require(
                        page.evaluate("document.documentElement.scrollWidth<=innerWidth"),
                        "Ground panel width",
                    )
                    if "StPauls" in key or "FosterHall" in key:
                        note("bottom")
                    button("views", "default").click()
                require("grade=" in page.url, "Grade bookmark")
                target.select_option("off")
                require(
                    page.locator("#gradeReading").is_hidden() and "grade=" not in page.url, "Ground toggle"
                )
                page.evaluate("window.scrollTo(0,0)")
        bridge = bool(assembly and spec["project"] == "Skybridge")
        require(
            bool(assembly and assembly.get("paths")) == bridge
            and page.locator("#deckPanel").is_visible() == bridge,
            "Bridge study visibility " + key,
        )
        if bridge:
            runs = assembly["paths"][["Main", "_LOD1", "_LOD2"][int(state[1])]]
            route = page.locator("#deckPath")
            reading = page.locator("#deckReading")
            amount = sum(len(row) for row in runs.values())
            holes = sum(len(s["gaps"]) for rows in runs.values() for s in rows)
            require(route.locator("option").count() == 2 + amount + holes, "Missing deck sections")
            route.select_option("all")
            require("共 " + str(amount) + " 段" in reading.inner_text(), "Bridge route count")
            if state == "a0" and "Folded" in key:
                note("landings")
            for name, segments in runs.items():
                for i, s in enumerate(segments):
                    choice = name + "/" + str(i)
                    route.select_option(choice)
                    message = reading.inner_text()
                    require(
                        "标高" in message
                        and "坡度" in message
                        and ("未命中" in message) == (s["ceiling"] is None)
                        and ("存在遮挡" in message) == s["blocked"],
                        "Deck reading " + key,
                    )
                    if s["gaps"]:
                        route.select_option(choice + "/0")
                        require(
                            "细缝中点" in reading.inner_text()
                            and ("连续板面" in reading.inner_text()) == (s["backing"] is not None),
                            "Missing gap witness",
                        )
                        if state == "a0":
                            note("sill")
            route.select_option("")
            require(not reading.text_content(), "Stale deck reading")
        meshes = spec["frames"][state]["meshes"]
        original = state[0] == "b"
        cuts = spec.get("crossings", {}).get(state)
        require(
            (cuts is not None) == (not assembly and not original and any(m["kind"] == "Win" for m in meshes))
            and page.locator("#cutStudy").is_visible() == bool(cuts),
            "Window line visibility " + state,
        )
        sight = spec.get("sightlines", {}).get(state)
        require(
            bool(sight) == bool(cuts) and page.locator("#sightPanel").is_visible() == bool(sight),
            "Sight-line scope",
        )
        if sight:
            require(
                int(page.locator("#sightNumber").get_attribute("max")) == len(sight["rays"])
                and page.locator("#sightFace option").count() == 1 + len(sight["largest"])
                and page.locator("#sightFace").is_visible() == bool(sight["largest"]),
                "Sight-line selection",
            )
        if cuts:
            require(
                page.locator("#cutLocation").is_visible() == bool(cuts["count"])
                and page.locator("#cutLocation option").count() == 1 + len(cuts["lines"]),
                "Window line count",
            )
        require(
            button("style", "risk").is_enabled()
            == (not original and any(m["kind"] == "Win" for m in meshes)),
            "Risk mode gate",
        )
        for label, values in [("total", meshes), ("body", [m for m in meshes if m["kind"] == "Body"])]:
            require(
                int(page.locator("#" + label).inner_text().replace(",", ""))
                == sum(m["triangles"] for m in values),
                "Displayed triangle count " + state,
            )
        frag = parse_qs(urlsplit(page.locator("#back").get_attribute("href")).fragment)
        if assembly:
            require(
                frag["id"] == [spec["project"] + "/" + assembly["members"][0]["model"]]
                and page.locator("#source").is_visible() == bool(assembly.get("joins"))
                and page.locator("#placements").is_visible()
                and int(page.locator("#scene").get_attribute("data-instances")) == len(assembly["members"]),
                "Assembly state",
            )
        else:
            require(frag["id"] == [key] and ("source" in frag) == original, "Return to model")
        require(
            page.evaluate("document.documentElement.scrollWidth<=innerWidth"), f"Overflow {width} {state}"
        )
        require(not errors, errors)

    ready("a0")
    note("initial")
    chapel = spec["asset"] == "NA_StPaulsChapelTrial_4x6"
    require(page.locator("#chapelEntry").is_visible() == chapel, "Entrance view scope")
    if chapel:
        page.locator("#focusEntry").click()
        for version in ("a", "b"):
            button("source", version).click()
            for i in range(3):
                button("level", str(i)).click()
                ready(version + str(i), exercise_ground=False)
                if version == "a":
                    selected = spec["oculus"]["faces"][i]
                    require(
                        len(selected) == 18
                        and all(spec["sightlines"]["a" + str(i)]["rays"][j] for j in selected),
                        "Oculus sight lines",
                    )
                # In this preview the window material is blue. The three source tiers
                # have warm stone or copper in front. A camera reset must fail this test.
                raw = page.locator("#scene").screenshot()
                view = Image.open(BytesIO(raw)).convert("RGB")
                x, y = view.width // 2, view.height // 2
                step = max(1, min(x, y) // 10)
                for dx, dy in ((0, 0), (-step, 0), (step, 0), (0, step), (0, -step)):
                    red, _, blue = view.getpixel((x + dx, y + dy))
                    require(
                        blue - red > 25 if version == "a" else red > blue, "Occluded or unfocused entrance"
                    )
                if thorough:
                    path_entry = screens / (tag + "-entry-" + version + str(i) + ".png")
                    path_entry.write_bytes(raw)
        button("level", "0").click()
        ready("b0")
        button("source", "a").click()
        ready("a0")
        button("views", "default").click()
        page.evaluate("window.scrollTo(0,0)")
    sight = spec.get("sightlines", {}).get("a0")
    if sight:
        pick_face = page.locator("#sightFace")
        if sight["largest"]:
            pick_face.select_option(str(sight["largest"][0][0]))
            require("沿窗面法线" in page.locator("#sightText").inner_text(), "Unconfirmed window")
            if thorough:
                note("aperture")
        positive = next((i for i, c in enumerate(sight["rays"]) if c), None)
        if positive is not None:
            field = page.locator("#sightNumber")
            field.fill(str(positive + 1))
            page.locator("#sightView").click()
            require(
                "青色射线" in page.locator("#sightText").inner_text() and "sight=1" in page.url, "Open window"
            )
            if thorough:
                note("ray")
                field.fill("0")
                field.press("Enter")
                require("请输入" in page.locator("#sightText").inner_text(), "Out-of-bounds face")
        page.locator("#sightReset").click()
        button("style", "base").click()
        require(not page.locator("#sightText").text_content() and "sight=1" not in page.url, "Reset sight")
        page.evaluate("window.scrollTo(0,0)")
    if spec.get("crossings", {}).get("a0", {}).get("count"):
        menu = page.locator("#cutLocation")
        menu.select_option("0")
        require(
            page.locator("#showCuts").is_checked() and "中点坐标" in page.locator("#cutPoint").inner_text(),
            "Line selection",
        )
        if thorough:
            note("intersection")
        page.locator("#showCuts").uncheck()
        require(page.locator("#cutPoint").is_hidden(), "Line toggle")
        menu.select_option("-1")
        page.evaluate("window.scrollTo(0,0)")
    pick = False
    if assembly:
        placed = assembly["members"]
        require(page.locator("#member option").count() == len(placed) + 1, "Member count")
        page.locator("#member").select_option(str(len(placed) - 1))
        require("平移" in page.locator("#placementInfo").inner_text(), "Member selection")
        page.locator("#member").select_option("-1")
        if assembly["marks"]:
            page.locator("#residual").select_option("0")
            require("到候选" in page.locator("#residualInfo").inner_text(), "Source residual")
            note("residual")
            page.locator("#residual").select_option("-1")
    if thorough:
        canvas = page.locator("#scene")
        canvas.focus()
        for code in ["ArrowLeft", "ArrowUp", "=", "-", "Home"]:
            page.keyboard.press(code)
        for view in ["default", "z", "top"]:
            button("views", view).click()
            box = canvas.bounding_box()
            for u, v in [
                (0.5, 0.5),
                (0.5, 0.64),
                (0.5, 0.38),
                (0.34, 0.52),
                (0.66, 0.55),
                (0.25, 0.5),
                (0.75, 0.5),
                (0.48, 0.24),
                (0.52, 0.74),
            ]:
                canvas.click(position={"x": box["width"] * u, "y": box["height"] * v})
                text = page.locator("#face").text_content()
                if ".fbx" in text and "U / V" in text and "X / Y / Z" in text:
                    pick = True
                    break
            if pick:
                break
        require(pick, "No triangle selected in " + key)
        button("views", "default").click()
        for v in ["in", "out"]:
            button("lens", v).click()
        for v in ("wire", "normal", "base", "risk"):
            node = button("style", v)
            if node.is_enabled():
                node.click()
                require(node.get_attribute("aria-pressed") == "true", "Style " + v)
        for layer in ("showGrid", "showParts", "showBody"):
            field = page.locator("#" + layer)
            field.uncheck()
            require(not field.is_checked(), layer)
            if layer == "showBody" and button("style", "risk").is_enabled():
                note("windows")
            field.check()
        button("level", "1").click()
        ready("a1")
    button("level", "2").click()
    ready("a2")
    if assembly:
        require(page.locator("#spot").is_hidden(), "Do not compare Main points at LOD2")
        page.reload(wait_until="domcontentloaded")
        ready("a2")
        if assembly.get("joins"):
            for tier in (2, 1, 0):
                if tier != 2:
                    button("level", str(tier)).click()
                    ready("a" + str(tier))
                menu = page.locator("#joint")
                samples = assembly["joins"][tier]["samples"]
                require(
                    menu.is_visible() == bool(samples) and menu.locator("option").count() == 1 + len(samples),
                    "Contact selector",
                )
                for i in range(len(samples)):
                    menu.select_option(str(i))
                    require("原冲突点" in page.locator("#jointDetails").inner_text(), "Contact detail")
                button("source", "q").click()
                ready("q" + str(tier))
                if samples:
                    require(menu.input_value() == str(len(samples) - 1), "Lost joint selection")
                    if tier == 0:
                        note("joint")
                if tier == 0:
                    page.reload(wait_until="domcontentloaded")
                    ready("q0")
                button("source", "a").click()
                ready("a" + str(tier))
    else:
        button("source", "b").click()
        ready("b2")
    if thorough and not assembly:
        button("level", "1").click()
        ready("b1")
        button("level", "0").click()
        ready("b0")
        page.reload(wait_until="domcontentloaded")
        ready("b0")
        # Multiple changes in one task must leave the latest request in control.
        page.evaluate("""() => {
          document.querySelector('#level [value="1"]').click();
          document.querySelector('#source [value="a"]').click();
          document.querySelector('#level [value="2"]').click();
        }""")
        ready("a2")
    if not assembly and (
        not thorough
        or spec["asset"]
        in {"NA_StPaulsChapelTrial_4x6", "MansuetoLibrary", "NA_GlassGallery_24m", "NA_GardenShrubBed_04"}
    ):
        # Follow a local measurement link, reload and switch LOD without losing the displayed layers.
        page.goto("about:blank")
        page.goto(path.resolve().as_uri() + "#lod=2&scope=body&az=225&el=35", wait_until="domcontentloaded")
        ready("a2")
        require(
            page.locator("#outlineView").is_visible()
            and not page.locator("#showParts").is_checked()
            and "225°" in page.locator("#outlineGuide").inner_text(),
            "Mask and camera state",
        )

        def frame():
            page.mouse.move(0, 0)
            # Use the actual uncomposited frame. A full-page capture can move the
            # grid by a fraction of a CSS pixel when an offscreen button is clicked.
            page.evaluate("window.scrollTo(0,0)")
            page.evaluate("()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))")
            image = page.evaluate("""() => {
                document.querySelector('#showGrid').dispatchEvent(new Event('change'));
                return document.querySelector('#scene').toDataURL('image/png').split(',')[1];
            }""")
            return Image.open(BytesIO(b64decode(image, validate=True))).convert("RGBA")

        before = frame()

        def max_delta():
            actual = frame()
            require(actual.size == before.size, "Viewport resize")
            return max(hi for _, hi in ImageChops.difference(before, actual).getextrema())

        page.locator("#showParts").check()
        button("views", "x").click()
        require(max_delta() > 32, "Expected a changed view")
        page.locator("#outlineReset").click()
        delta = max_delta()
        require(
            not page.locator("#showParts").is_checked() and delta == 0,
            f"Contour angle reset {key} {width}, maximum pixel delta {delta}",
        )
        button("level", "0").click()
        ready("a0")
        page.reload(wait_until="domcontentloaded")
        ready("a0")
        require(
            page.locator("#outlineView").is_visible() and not page.locator("#showParts").is_checked(),
            "Restored measurement angle",
        )
        page.goto("about:blank")
        page.goto(path.resolve().as_uri() + "#lod=1&scope=whole&az=0&el=70", wait_until="domcontentloaded")
        ready("a1")
        require(
            page.locator("#showParts").is_checked() and "70°" in page.locator("#outlineGuide").inner_text(),
            "Whole-model perspective",
        )
    if spec.get("ground") and ("StPauls" in key or "FosterHall" in key):
        page.goto("about:blank")
        page.goto(path.resolve().as_uri() + "#lod=1&grade=1", wait_until="domcontentloaded")
        ready("a1")
        target = page.locator("#gradeMode")
        require(target.input_value() == "zero" and page.locator("#gradeReading").is_visible(), "Ground link")
        target.select_option("xn")
        button("level", "2").click()
        ready("a2")
        page.reload(wait_until="domcontentloaded")
        ready("a2")
        require(
            target.input_value() == "xn" and "参考网格" in page.locator("#gradeReading").inner_text(),
            "Preserve slope across LOD and reload",
        )
    page.close()
    require(not errors, errors)
    print(width, key, "ok", flush=True)
    return dict(
        width=width,
        model=key,
        states=(6 if assembly.get("joins") else (3 if thorough else 2))
        if assembly
        else (6 if thorough else 3),
        selection=pick,
        passed=True,
    )


def run(home, screens, items):
    screens.mkdir(exist_ok=True, parents=True)
    site = home / "spatial"
    files = [site / (key + ".html") for key in items] if items else sorted(site.glob("*/*.html"))
    require(files, "No orbit pages")
    results = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            args=["--disable-background-networking"],
        )
        for width, height in ((1350, 870), (390, 844), (320, 755), (860, 1060)):
            context = browser.new_context(
                offline=True, locale="zh-CN", viewport=dict(width=width, height=height)
            )
            for file in files if width == 1350 else files[:1]:
                results.append(test_page(context, file, screens, width, width == 1350))
            context.close()
        browser.close()
    (screens / "orbit-tests.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("screens", type=Path)
    cli.add_argument("models", nargs="*")
    args = cli.parse_args()
    run(args.folder, args.screens, args.models)
