# 圣保罗礼拜堂的分离模型、庭院与夜景

本次覆盖 1 栋建筑。候选共 19 个文件，含 8 个 FBX、10 张 PNG、1 份设置。
Blender 逐一回读了 8 个 FBX。1 组带有进一步观察项。**全套尚待游戏 Editor 导入和保存重载。**

[来源版本 50edf4ed](https://github.com/YansongG-HKU/Columbia-CS2-Assets-Next/commit/50edf4edc301264c4ca72c83bf1f55bb3b960cfe) · [跟踪 #2](https://github.com/YansongG-HKU/Columbia-CS2-Assets-Next/issues/2) · [草稿 PR #3](https://github.com/YansongG-HKU/Columbia-CS2-Assets-Next/pull/3)

## 核查顺序

1. 按[来源清单](https://github.com/YansongG-HKU/Columbia-CS2-Assets-Next/blob/model-qa/20261226-strict/quality/20261226/source-ledger.json)核对纳入的文件及摘要。此处单列 Next 分离版，原版另见 Columbia。
2. 查阅[模型表](https://github.com/YansongG-HKU/Columbia-CS2-Assets-Next/blob/model-qa/20261226-strict/quality/20261226/models.csv)、[窗面表](https://github.com/YansongG-HKU/Columbia-CS2-Assets-Next/blob/model-qa/20261226-strict/quality/20261226/windows.csv)、[玻璃、草地和水面表](https://github.com/YansongG-HKU/Columbia-CS2-Assets-Next/blob/model-qa/20261226-strict/quality/20261226/surfaces.csv)、[主体表面复核](https://github.com/YansongG-HKU/Columbia-CS2-Assets-Next/blob/model-qa/20261226-strict/quality/20261226/finishes.csv)、[汇总](https://github.com/YansongG-HKU/Columbia-CS2-Assets-Next/blob/model-qa/20261226-strict/quality/20261226/validation.json)。完整下载包在 `QA/` 提供相同记录。`models.csv` 中的 `directory` 给出相对路径，`observations` 给出复查项目。空表仅有表头。
3. 查看文件前后变化。建筑主体 LOD1 的三角面数严格低于主体近景的一半，LOD2 至多 500 个三角面。独立网格另列，不能把主体面数当成整件开销。道具单列。
4. 用本仓的分离版做单件试导入，检查窗面、屋面、草地、双灯、发光与近中远切换。与 Columbia 原版同名，分开试验。按照[官方导入流程](https://www.paradoxinteractive.com/games/cities-skylines-ii/news/adding-custom-assets)选择项目、资产目录和匹配的预设。在隔离项目中保留相对目录、共享贴图和 `settings.json`。在跟踪单记录游戏版本、预设、导入日志、截图及保存重载结果。

主包保留建筑本身，庭院草地和双灯在五仓复核包中另列场地参考。注意地基、窗后遮挡和室内发光。

## 补充视角

[分层复核](https://github.com/YansongG-HKU/Columbia-CS2-Assets-Next/blob/model-qa/20261226-strict/quality/20261226/perspectives.csv)从首轮表面修复后开始。单体共设 168 个补充视角，包括 72 个 768 像素视角。先做几何相交检查，没有同向重叠对的主体可直接排除。单体冲突采样 0 → 0。0 个层级有补修，另做 0 次补修前后轮廓对照，最大可见深度变化为 0.00000 毫米。 部分视角也用于方案选择，和下面的复测有重合。不要将两组数字相加。

## 数值精度与切线

[逐文件结果](https://github.com/YansongG-HKU/Columbia-CS2-Assets-Next/blob/model-qa/20261226-strict/quality/20261226/precision.csv)包含 8 份 FBX 检查，其中 0 份仅供指定组合。核对原始平滑层长度、法线和已有切线数据。局部坐标和 UV 分别模拟转为单精度，检查三角形面积和朝向。未检出坍缩或翻转。

作为敏感性检查，若进一步把 UV 直接量化到半精度，4,499 个三角面的 UV 会退化，另计 69 次朝向翻转。未确认 Editor 会做这种量化。原始 UV 保持现有精度，实机需近看小窗、细格栅和石材接缝。

## 入口圆窗

[哥大校园导览第 8 页](https://visit.columbia.edu/sites/visit.columbia.edu/files/content/Final%20VC%20updated%20walking-tour-and-map.pdf#page=8)提到礼拜堂入口上方的圆窗。尺度和位置沿用本仓原有近景窗面。以下数值仅用于模型复核。

原近、中景屋顶端面遮住完整圆窗。两个层级各将端面的 3 个顶点后退 0.40 米，保留原窗面和石质背板。中景从近景复用 120 个朝外窗框三角面。远景调整既有背板中心与半径，复用近景的 18 个圆窗三角面及原有室内 UV。主体面数为 22,712、11,355、500，计入独立网格分别为 23,187、11,830、1,200。主体表面修订前后统计均以圆窗恢复之后为准。

档位 | 抽样可见的窗面 | 正面无遮挡面积下界 | 窗后支撑距离
--- | ---: | ---: | ---:
近 | 18 / 18 | 2.9678 / 3.0902 m² | 50.00–50.00 mm
中 | 18 / 18 | 2.9678 / 3.0902 m² | 19.83–50.00 mm
远 | 18 / 18 | 3.0902 / 3.0902 m² | 139.99–139.99 mm

每档 18 个玻璃三角面均未检出穿过主体的交线。以正面平行投影估计净开口，详见 [校验记录](https://github.com/YansongG-HKU/Columbia-CS2-Assets-Next/blob/model-qa/20261226-strict/quality/20261226/validation.json) 的 `chapel_oculus`。请在 Editor 正视入口，缓慢斜移并切换日夜与 LOD，复核窗框轮廓、窗后深浅、发光与贴图接缝。

## 表面与遮挡

主体以调整表面前的版本作对照。在 25 个 512 像素视角和 32 个 640 像素视角中检查同向、局部距离不超过 0.02 毫米的重叠三角面。桥体另看下方。检查接近可见表层的采样点，标出基础色通道差至少 12 或法线差超过 5° 的冲突。同一视角中相同像素只计一次，再按视角和主体累计。

- 共检查 3 个主体层级，修订 2 个。上述冲突采样数由 246,538 降至 0。
- 修订处另用 96 个视角复测，桥体用 144 个。加测冲突 0 次。修订前后轮廓一致，深度变化超过 1 毫米的采样为零。部分加测视角用于修订取舍。
- 窗后正向支撑在 3 米内命中 66,478 / 66,478 个探针。没有窗面时两项均为零。遮挡、背面命中、透明过滤、地基和光照仍需实机复查。

## 下载与重建

仓库保存了[增量索引](https://github.com/YansongG-HKU/Columbia-CS2-Assets-Next/blob/model-qa/20261226-strict/quality/20261226/payload/index.json)和 `changes.zip.partNNN` 分片。分片需要匹配的输入，不能直接导入。维护者可在 [GitHub Releases](https://github.com/YansongG-HKU/Columbia-CS2-Assets-Next/releases) 查看未发布的草稿文件 `CS2-Next-20261226-r3.zip`。草稿只供有相应仓库权限的协作者使用。本次使用独立 ZIP，旧版仅供回退。

从[共用工具](https://github.com/YansongG-HKU/Columbia-CS2-Assets-Next/tree/model-qa/20261226-strict/tools/cs2_models)取同一分支的脚本，以下命令在该工具目录执行。`QUALITY` 表示此仓库的 `quality/20261226` 的实际路径。校验下载包需要 Python 3.11 或更新版本。独立地从 Git 获取索引，勿以包内索引自证。

用 GitHub CLI 下载完整 ZIP。已下载时从第二条命令开始，第三条在解压后执行。

```sh
gh release download model-qa-20261226-strict -R YansongG-HKU/Columbia-CS2-Assets-Next -p "CS2-Next-20261226-r3.zip" --skip-existing -D .
python delivery.py QUALITY CS2-Next-20261226-r3.zip
python replay.py verify QUALITY/payload Ready/Next
```

后两条分别校验包内文件及复核记录、解压后的模型目录。若持有来源清单所列的 `reference/` 或 `separated/` 原件，在单独环境安装 `zstandard==0.25.0`。用包含这些目录的路径替代 `INPUT`，向不存在的 `OUTPUT` 恢复。

```sh
python replay.py restore QUALITY/payload INPUT OUTPUT
```

当前记录只覆盖文件与离线几何。游戏内表现、可玩性、帧耗与发布均待验证。
