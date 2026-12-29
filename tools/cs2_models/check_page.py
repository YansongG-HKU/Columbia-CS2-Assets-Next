"""Open the delivered file offline in a disposable Chromium profile."""

from pathlib import Path
import argparse
import csv
import json
from urllib.parse import unquote, urlsplit
from playwright.sync_api import sync_playwright
from pack import require


def all_links(page, folder, data, width):
    """Exercise every detail panel and resolve every visible project link offline."""
    result = page.evaluate("""() => {
      const links=new Set();
      let sites=0,modes=0;
      const errors=[];
      function check(ok,id){if(!ok)errors.push(id);}
      for (const m of record.models) {
        select(m.id,null);
        check($('name').textContent===m.asset,m.id+' heading');
        const previous=prior, scope=include;
        include=true;
        for(const source of [false,true]){
          prior=source;
          costPanel();
          const parts=[...$('costRows').rows];
          const totals=source?m.allBefore:m.all;
          check(!$('costPanel').hidden && $('costHead').querySelectorAll('.costBar').length===3 &&
            parts.length>0 && parts[0].dataset.part==='0' &&
            parts.every(r=>m.lodParts.every((levels,i)=>r.cells[i+1].textContent===number(levels[source?0:1][+r.dataset.part]))) &&
            totals.every((sum,i)=>sum===parts.reduce((acc,r)=>acc+Number(r.cells[i+1].textContent.replaceAll(',','')),0)),m.id+' LOD parts');
        }
        prior=previous;include=scope;costPanel();
        if(record.hasFinishes){
          check(m.finishes.length===3 && m.finishes.every(r=>r.supplement===(m.kind==='bridge'?216:168)
             && r.groupViews===(r.placements?(m.p==='Skybridge'?298:225):0)
             && r.supplementalAfter===0 && r.placedAfter===0),m.id+' tiers');
          check($('geometryChecks').textContent.includes('补充视角'),m.id+' perspective detail');
          if(m.finishes.some(item=>item.changed)){
            check($('geometryChecks').textContent.includes('深度变化超过'),m.id+' surface detail');
          }
        }
        if(record.hasContours){
          $('outlines').open=true;
          const items=[...document.querySelectorAll('#comparison figure')];
          check(items.length===4&&items.every((box,i)=>{
            const row=m.contours[i],s=row.stats;
            const link=box.querySelector('a');
            return box.querySelector('img')?.getAttribute('src')===row.image&&
              box.textContent.includes((s.min_iou*100).toFixed(2)+'%')&&
              (m.orbit?link?.getAttribute('href')===m.orbit+'#lod='+row.level.at(-1)+'&scope='+row.scope+
                '&az='+s.worst_azimuth+'&el='+s.worst_elevation:!link);
          }),m.id+' silhouette links');
        }
        if(m.plot){
          sites++;
          $('site').open=true;
          if(m.orbit){
            const links=[...$('siteInfo').querySelectorAll('a')].map(a=>a.getAttribute('href'));
            check(m.ground && Object.keys(m.ground).length===3 && links.includes('ground.csv') &&
                links.includes(m.orbit+'#grade=1') && $('siteInfo').textContent.includes('合并投影面积'),
                m.id+' grade details');
          }
          for(const button of $('siteModes').querySelectorAll('button')){
            if(button.hidden)continue;
            button.click();
            const drawing=$('siteDiagram').querySelector('svg');
            check(drawing && !/NaN|Infinity/.test(drawing.outerHTML) &&
              button.getAttribute('aria-pressed')==='true',m.id+' lot '+button.value);
            const spans=button.value==='named'?m.plot.edges.reduce((v,e)=>v+e.spans.length,0):0;
            check(drawing.querySelectorAll('line.overrun').length===spans,m.id+' lot intervals');
            modes++;
          }
        }
        const deps=document.querySelector('#files .dependencies');
        check(Boolean(deps)===Boolean(m.outsideMaps.length),m.id+' dependency presence');
        if(deps){
          deps.open=true;
          check(JSON.stringify([...deps.querySelectorAll('li a')].map(a=>a.textContent))===
            JSON.stringify(m.outsideMaps)&&deps.textContent.includes(m.asset),m.id+' outside maps');
        }
        const groups=Object.values(record.groups).filter(g=>g.orbit&&g.project===m.p&&Object.hasOwn(g.members,m.asset));
        const links3d=[...document.querySelectorAll('a.group-orbit')];
        check(groups.length===links3d.length&&groups.every(g=>links3d.some(a=>
          a.getAttribute('href')===g.orbit+'#from='+encodeURIComponent(m.asset))),m.id+' assembly links');
        const seams=groups.filter(g=>g.joint);
        const jointLinks=[...document.querySelectorAll('a.joint-orbit')];
        check(seams.length===jointLinks.length&&seams.every(g=>jointLinks.some(a=>
          a.getAttribute('href')===g.orbit+'#from='+encodeURIComponent(m.asset)+'&assembly=1')),m.id+' joint links');
        check(document.documentElement.scrollWidth<=innerWidth+1,m.id+' layout');
        for(const a of document.querySelectorAll('a[href]')){
          if(!a.closest('[hidden]'))links.add(a.getAttribute('href'));
        }
      }
      return {links:[...links],sites,modes,errors};
    }""")
    require(not result["errors"], str(result["errors"][:8]))
    require(result["sites"] == sum("plot" in m for m in data["models"]), "Site coverage")
    keys = {r["id"] for r in data["models"]}
    for ref in result.pop("links"):
        parsed = urlsplit(ref)
        if parsed.scheme:
            require(ref == "https://www.openstreetmap.org/copyright", "Unreviewed external address")
        elif parsed.path:
            path = folder / unquote(parsed.path)
            require(
                path.resolve().is_relative_to(folder.resolve()) and path.exists(), "Missing local link " + ref
            )
        elif parsed.fragment.startswith("id="):
            require(unquote(parsed.fragment[3:]).split("&")[0] in keys, "Unknown model link " + ref)
    return dict(width=width, **result)


def run(folder, screens):
    url = (folder / "index.html").resolve().as_uri()
    with (folder / "models.csv").open(encoding="utf-8-sig", newline="") as fp:
        table = list(csv.DictReader(fp))
    with (folder / "checks.csv").open(encoding="utf-8-sig", newline="") as fp:
        files = list(csv.DictReader(fp))
    screens.mkdir(exist_ok=True, parents=True)
    report = {"models": len(table), "assets_on_disk": len(files), "tests": []}
    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            args=["--disable-background-networking"],
        )
        for name, width, height in [
            ("desktop", 1440, 1000),
            ("small", 390, 844),
            ("narrow", 320, 720),
            ("tablet", 860, 1050),
        ]:
            context = browser.new_context(
                viewport={"width": width, "height": height}, offline=True, locale="zh-CN"
            )
            page = context.new_page()
            page.set_default_timeout(120000)
            issues = []
            page.on("pageerror", lambda e: issues.append(str(e)))
            page.on(
                "request",
                lambda r: issues.append("network " + r.url)
                if r.url.startswith(("http:", "https:"))
                else None,
            )
            page.goto(url)
            data = json.loads(page.locator("#data").text_content())
            require(
                len(data["models"]) == len(table)
                and sum(c["files"] for c in data["counts"].values()) == len(files),
                "Report drift",
            )
            require(
                all(
                    row["asset"] == item["asset"]
                    and [int(row["body_" + stage]) for stage in ("Main", "LOD1", "LOD2")] == item["body"]
                    for row, item in zip(table, data["models"])
                ),
                "Numbers",
            )

            def images():
                page.wait_for_function(
                    "() => document.querySelectorAll('#views img').length===3 && [...document.querySelectorAll('#views img')].every(i=>i.complete && i.naturalWidth===432)"
                )
                require(
                    page.evaluate("document.documentElement.scrollWidth<=innerWidth"),
                    "Horizontal overflow " + name,
                )

            images()
            if name in ("desktop", "small"):
                page.screenshot(path=str(screens / (name + ".png")), full_page=True)
            if data.get("hasContours"):
                panel = page.locator("#outlines")
                panel.locator("summary").click()
                page.locator("#comparison").scroll_into_view_if_needed()
                page.wait_for_function("""()=>[...document.querySelectorAll('#comparison img')].every(i=>
                    i.complete&&i.naturalWidth===256&&i.naturalHeight===256)""")
                require(page.locator("#comparison figure").count() == 4, "Contour images")
                if name in ("desktop", "narrow"):
                    panel.screenshot(path=str(screens / ("outlines-" + name + ".png")))
                panel.locator("summary").click()
            item = data["models"][0]
            require(page.locator("#orbit").is_visible() == ("orbit" in item), "3D link mode")
            if "orbit" in item:
                require(
                    page.locator("#orbit").get_attribute("href") == item["orbit"] + "#source=0",
                    "Candidate link",
                )
            require(
                page.locator("#campusLinks").is_visible() == ("Chicago" in data["counts"]), "Placement links"
            )
            require(page.locator("#finishLinks").is_visible() == data["hasFinishes"], "Finish links")
            if data["hasFinishes"]:
                with (folder / "finishes.csv").open(encoding="utf-8-sig", newline="") as f:
                    rechecks = list(csv.DictReader(f))
                require(len(rechecks) == 3 * len(table), "Surface coverage")
                with (folder / "perspectives.csv").open(encoding="utf-8-sig", newline="") as f:
                    detail = list(csv.DictReader(f))
                require(
                    len(detail) == len(rechecks)
                    and all(
                        all(r[k] == s[k] for k in ("project", "body", "output_body_sha256"))
                        and r["pixels_after"] == r["member_pixels_after"] == "0"
                        for r, s in zip(detail, rechecks, strict=True)
                    ),
                    "Perspective coverage",
                )
            if item.get("plot"):
                page.locator("#siteTitle").click()
                page.locator("#siteModes [value=shifted]").click()
                require(page.locator("#siteDiagram svg").is_visible(), "Site diagram")
                require(
                    page.evaluate("document.documentElement.scrollWidth<=innerWidth"), "Site overflow " + name
                )
                if name in ("desktop", "narrow"):
                    page.locator("#site").screenshot(path=str(screens / ("site-" + name + ".png")))
                page.locator("#siteTitle").click()
            page.locator("#cb").click()
            images()
            require(page.locator("#views img").first.get_attribute("src").endswith("0B.webp"), "Camera")
            page.locator("#prior").click()
            images()
            require(
                "source=1" in page.url
                and page.locator("#views img").first.get_attribute("src").startswith("originals/"),
                "Originals",
            )
            if "orbit" in item:
                require(
                    page.locator("#orbit").get_attribute("href") == item["orbit"] + "#source=1",
                    "Original link",
                )
            page.reload()
            images()
            require(page.locator("#prior").get_attribute("aria-pressed") == "true", "Restore prior")
            page.locator("#revised").click()
            images()
            require(
                page.locator("#views img").first.get_attribute("src").startswith("previews/"), "Candidate"
            )
            require(page.locator("#costPanel").is_hidden(), "Body-only totals")
            page.locator("#include").click()
            require(
                page.locator("#costPanel").is_visible()
                and page.evaluate("document.documentElement.scrollWidth<=innerWidth"),
                "Part totals " + name,
            )
            page.locator("#costPanel").screenshot(path=str(screens / ("parts-" + name + ".png")))
            require(
                page.locator("#rows strong").first.inner_text().replace(",", "")
                == str(data["models"][0]["all"][0]),
                "Total count",
            )
            page.locator("#views button").last.click()
            page.wait_for_selector("#zoom[open]")
            page.keyboard.press("Escape")
            require(not page.locator("#zoom").is_visible(), "Escape")
            page.locator("#project").select_option("Skybridge")
            require(
                page.locator("#list button").count() == data["counts"]["Skybridge"]["assets"], "Repository"
            )
            if name == "desktop":
                page.locator("#list button").first.focus()
                page.keyboard.press("ArrowDown")
                require(page.locator("#list button").nth(1).get_attribute("aria-current") == "true", "Arrow")
                page.keyboard.press("End")
            else:
                page.locator("#mobile").select_option(index=2)
            images()
            selected = page.locator("#name").inner_text()
            previous = page.url
            page.reload()
            images()
            require(page.locator("#name").inner_text() == selected and page.url == previous, "Restore")
            page.locator("#ca").click()
            page.go_back()
            images()
            require(page.locator("#cb").get_attribute("aria-pressed") == "true", "History")
            page.locator("#search").fill("zzzdummy998")
            require(page.locator("#empty").is_visible(), "Empty")
            page.locator("#reset2").click()
            images()
            page.locator("#search").fill("Chapel")
            require(page.locator("#list button").count() >= 1, "Search")
            page.locator("button[type=reset]").click()
            if "Chicago" in data["counts"]:
                page.locator("#search").fill("BeecherHall")
                images()
                page.locator("#assemblies > summary").click()
                page.wait_for_function(
                    "() => document.querySelectorAll('#ensemble img').length===3 && [...document.querySelectorAll('#ensemble img')].every(i=>i.complete && i.naturalWidth===640)"
                )
                page.locator("#cb").click()
                page.wait_for_function(
                    "() => [...document.querySelectorAll('#ensemble img')].every(i=>i.complete && i.src.endsWith('B.webp') && i.naturalWidth===640)"
                )
                require(
                    page.evaluate("document.documentElement.scrollWidth<=innerWidth"),
                    "Assembly overflow " + name,
                )
                if name == "desktop":
                    page.screenshot(path=str(screens / "assembly.png"), full_page=True)
                require("模型表面" in page.locator("#ensemble").inner_text(), "Surface comparison")
                page.locator("button[type=reset]").click()
            if "Skybridge" in data["counts"]:
                page.locator("#search").fill("SkybridgeL12x10")
                images()
                page.locator("#assemblies > summary").click()
                page.wait_for_function(
                    "() => document.querySelectorAll('#ensemble img').length===3 && [...document.querySelectorAll('#ensemble img')].every(i=>i.complete && i.naturalWidth===640)"
                )
                require(
                    page.locator("#groupTable").get_attribute("href") == "Skybridge/attachments.csv",
                    "Bridge CSV",
                )
                if page.locator("#ensemble .group-orbit").count():
                    require(
                        page.locator("#ensemble .deck-table").first.get_attribute("href")
                        == "Skybridge/bridge-paths.csv"
                        and (folder / "Skybridge/bridge-paths.csv").is_file(),
                        "Missing deck measurements",
                    )
                page.locator("#prior").click()
                images()
                require(
                    page.locator("#ensemble img").first.get_attribute("src").startswith("assemblies/"),
                    "Group must always use candidate",
                )
                require(
                    page.evaluate("document.documentElement.scrollWidth<=innerWidth"), "Bridge layout " + name
                )
                page.locator("button[type=reset]").click()
            # Use the independent CSV columns, not the tags under test.
            for tag in ("totalMid", "totalFar"):
                key = "including_submeshes_"
                buildings = [r for r in table if r["kind"] == "building"]
                if tag == "totalMid":

                    def ratio(row):
                        return int(row[key + "LOD1"]) / int(row[key + "Main"])

                    expected = sorted((r for r in buildings if ratio(r) >= 0.5), key=ratio, reverse=True)
                else:
                    expected = sorted(
                        (r for r in buildings if int(r[key + "LOD2"]) > 500),
                        key=lambda r: int(r[key + "LOD2"]),
                        reverse=True,
                    )
                ids = [r["project"] + "/" + r["asset"] for r in expected]
                button = page.locator("#" + tag)
                require(button.locator("b").text_content() == str(len(ids)) + " 组", tag + " count")
                require(button.is_enabled() == bool(ids), tag + " button")
                if ids:
                    page.locator("#search").fill("not_an_asset")
                    button.click()
                    require(
                        page.locator("#list button").evaluate_all("items=>items.map(b=>b.dataset.id)") == ids
                        and page.locator("#mobile").input_value() == ids[0]
                        and page.locator("#tag").input_value() == tag
                        and page.locator("#include").get_attribute("aria-pressed") == "true"
                        and page.locator("#costPanel").is_visible()
                        and page.evaluate("document.documentElement.scrollWidth<=innerWidth"),
                        tag + " listing",
                    )
                    anchored = page.url
                    page.reload()
                    require(
                        page.url == anchored
                        and page.locator("#mobile").input_value() == ids[0]
                        and page.locator("#costPanel").is_visible(),
                        tag + " link",
                    )
                    page.locator("button[type=reset]").click()
                page.locator("#tag").select_option(tag)
                require(page.locator("#list button").count() == len(ids), tag + " filter")
                page.locator("button[type=reset]").click()
            for tag in ("budget", "shape", "window", "material", "lot", "extras", "averaging"):
                page.locator("#tag").select_option(tag)
                require(
                    page.locator("#list button").count() == sum(tag in m["tags"] for m in data["models"]), tag
                )
            page.locator("button[type=reset]").click()
            if name in ("desktop", "narrow"):
                report.setdefault("all_models", []).append(all_links(page, folder, data, width))
            page.goto(url + "#id=no-such&view=B")
            page.reload()
            images()
            # A script-invalid URL must resolve without inserting raw markup.
            page.evaluate("location.hash='id=%3Cimg%20src%3Dx%3E'")
            page.wait_for_function("() => document.querySelector('#alert').textContent.length>0")
            require(page.locator("#alert img").count() == 0, "Hash injection")
            require(not issues, issues)
            report["tests"].append({"width": width, "height": height, "passed": True})
            print(name, "ok", len(table), len(files), flush=True)
            context.close()
        browser.close()
    (screens / "browser-tests.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("screens", type=Path)
    args = cli.parse_args()
    run(args.folder, args.screens)
