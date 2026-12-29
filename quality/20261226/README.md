# 圣保罗礼拜堂的分离模型、庭院与夜景

本次覆盖 1 栋建筑。候选共 19 个文件，含 8 个 FBX、10 张 PNG、1 份设置。
Blender 逐一回读了 8 个 FBX。1 组带有进一步观察项。**全套尚待游戏 Editor 导入和保存重载。**

[来源版本 50edf4ed](https://github.com/YansongG-HKU/Columbia-CS2-Assets-Next/commit/50edf4edc301264c4ca72c83bf1f55bb3b960cfe) · [跟踪 #2](https://github.com/YansongG-HKU/Columbia-CS2-Assets-Next/issues/2) · [草稿 PR #3](https://github.com/YansongG-HKU/Columbia-CS2-Assets-Next/pull/3)

## 核查顺序

1. 按[来源清单](https://github.com/YansongG-HKU/Columbia-CS2-Assets-Next/blob/model-qa/20261226-strict/quality/20261226/source-ledger.json)核对纳入的文件及摘要。另校验了 0 份历史增量。旧版记录保留用于比对。
2. 查阅[模型表](https://github.com/YansongG-HKU/Columbia-CS2-Assets-Next/blob/model-qa/20261226-strict/quality/20261226/models.csv)、[窗面表](https://github.com/YansongG-HKU/Columbia-CS2-Assets-Next/blob/model-qa/20261226-strict/quality/20261226/windows.csv)、[玻璃、草地和水面表](https://github.com/YansongG-HKU/Columbia-CS2-Assets-Next/blob/model-qa/20261226-strict/quality/20261226/surfaces.csv)、[主体表面复核](https://github.com/YansongG-HKU/Columbia-CS2-Assets-Next/blob/model-qa/20261226-strict/quality/20261226/finishes.csv)、[汇总](https://github.com/YansongG-HKU/Columbia-CS2-Assets-Next/blob/model-qa/20261226-strict/quality/20261226/validation.json)。完整下载包在 `QA/` 提供相同记录。`models.csv` 中的 `directory` 给出相对路径，`observations` 给出复查项目。空表仅有表头。
3. 查看文件前后变化。建筑主体 LOD1 的三角面数严格低于主体近景的一半，LOD2 至多 500 个三角面。独立网格另列，不能把主体面数当成整件开销。道具单列。
4. 用本仓的分离版做单件试导入，检查窗面、屋面、草地、双灯、发光与近中远切换。与 Columbia 原版同名，分开试验。按照[官方导入流程](https://www.paradoxinteractive.com/games/cities-skylines-ii/news/adding-custom-assets)选择项目、资产目录和匹配的预设。在隔离项目中保留相对目录、共享贴图和 `settings.json`。在跟踪单记录游戏版本、预设、导入日志、截图及保存重载结果。

近、中、远景主体分别为 22,712、11,235、500 个三角面。计入独立窗面等网格后为 23,187、11,710、1,182。主体包保留建筑自身数据。双灯按场地参考单独摆放。注意地基、窗后遮挡和室内发光。

## 表面与遮挡

主体以调整表面前的版本作对照。在 25 个 512 像素视角和 32 个 640 像素视角中检查同向、局部距离不超过 0.02 毫米的重叠三角面。桥体另看下方。检查接近可见表层的采样点，标出基础色通道差至少 12 或法线差超过 5° 的冲突。同一视角中相同像素只计一次，再按视角和主体累计。

- 共检查 3 个主体层级，修订 2 个。上述冲突采样数由 246,490 降至 0。
- 修订处另用 96 个视角复测，桥体用 144 个。加测冲突 0 次。修订前后轮廓一致，深度变化超过 1 毫米的采样为零。部分加测视角用于修订取舍。
- 窗后正向支撑在 3 米内命中 65,704 / 65,704 个探针。没有窗面时两项均为零。遮挡、背面命中、透明过滤、地基和光照仍需实机复查。

## 下载与重建

当前复核版为 r2。礼拜堂主体和 LOD1 各去掉 3 个切分产生的微小碎面，窗面、远景、贴图和设置仍使用原文件。草稿内无 r2 标记的初版仅供对照。

仓库保存了[增量索引](https://github.com/YansongG-HKU/Columbia-CS2-Assets-Next/blob/model-qa/20261226-strict/quality/20261226/payload/index.json)和 `changes.zip.partNNN` 分片。分片需要匹配的输入，不能直接导入。维护者可在 [GitHub Releases](https://github.com/YansongG-HKU/Columbia-CS2-Assets-Next/releases) 查看未发布的草稿文件 `CS2-Next-20261226-r2.zip`。草稿只供有相应仓库权限的协作者使用。

从[共用工具](https://github.com/YansongG-HKU/Columbia-CS2-Assets-Next/tree/model-qa/20261226-strict/tools/cs2_models)取同一分支的脚本，以下命令在该工具目录执行。`QUALITY` 表示此仓库的 `quality/20261226` 的实际路径。校验下载包需要 Python 3.11 或更新版本。独立地从 Git 获取索引，勿以包内索引自证。

```sh
python delivery.py QUALITY CS2-Next-20261226-r2.zip
python replay.py verify QUALITY/payload Ready/Next
```

第一条校验下载包中的每个模型文件和复核记录，第二条校验解压后的模型目录。若持有来源清单所列的 `reference/` 或 `separated/` 原件，在单独环境安装 `zstandard==0.25.0`。用包含这些目录的路径替代 `INPUT`，向不存在的 `OUTPUT` 恢复。

```sh
python replay.py restore QUALITY/payload INPUT OUTPUT
```

当前记录只覆盖文件与离线几何。游戏内表现、可玩性、帧耗与发布均待验证。
