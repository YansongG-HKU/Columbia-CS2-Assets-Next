# 城市天际线 II 模型检查与修订

这里保存五个仓库共用的建模规则、已选修订、增量恢复程序和复核页面生成器。模型与逐件结果在各仓库的 `quality/20261226/`。所有命令只处理指定目录，不调用游戏，不向社区上传。离线检查、Blender 回读、编辑器验收和发布分开记录。

| 仓库与校验目录 | 来源提交 | 建筑 | 道具 | 连桥 | FBX | PNG | 设置 |
|---|---|---:|---:|---:|---:|---:|---:|
| [Next](../../quality/20261226/README.md) | `50edf4ed` | 1 | 0 | 0 | 8 | 10 | 1 |
| [Columbia](https://github.com/YansongG-HKU/Columbia-CS2-Assets/tree/model-qa/20261226-strict/quality/20261226) | `1590175e` | 19 | 8 | 0 | 176 | 242 | 27 |
| [Penn](https://github.com/YansongG-HKU/Penn-CS2-Assets/tree/model-qa/20261226-strict/quality/20261226) | `2b4d7993` | 46 | 5 | 0 | 299 | 449 | 51 |
| [Chicago](https://github.com/YansongG-HKU/UChicago-Campus-CS2-Assets/tree/model-qa/20261226-strict/quality/20261226) | `699f3709` | 88 | 1 | 0 | 554 | 506 | 89 |
| [Skybridge](https://github.com/YansongG-HKU/CS2-Skybridge-Assets/tree/model-qa/20261226-strict/quality/20261226) | `4d01d55c` | 0 | 16 | 11 | 84 | 98 | 27 |

按仓库分别计数，共 195 组、585 个主体层级和 2,621 个文件。两套 St. Paul's Chapel 保持各自的资产目录，不应同时导入同名工程。每仓的 `source-ledger.json` 提供完整来源提交、逐文件校验值和排除项。核对历史增量、备选导出与源场景的结果单列，不能将其计成额外的成品。交通连接实验和原生车道连接代码不含本轮可导入的模型集。

- 查看全部模型时，请从 Next 的 [Releases](https://github.com/YansongG-HKU/Columbia-CS2-Assets-Next/releases) 选离线复核包，按[复核包说明](REVIEW.zh-CN.md)操作。未发布的草稿仅供有相应权限的人员访问。
- 需要一组独立模型时，按对应仓库的 README 取完整 ZIP。保留署名、许可和相对路径，尤其是 [Columbia 的雕塑与场地资料](https://github.com/YansongG-HKU/Columbia-CS2-Assets/blob/model-qa/20261226-strict/quality/20261226/CREDITS.md)。
- 要复查几何规则、取样边界和剩余人工验收项，见[检查依据与设计](REPORT-DESIGN.md)。三维预览只用于定位，正式导入请用 `Ready` 中的 FBX、PNG 和设置。

## 礼拜堂入口实测对照

| 原始近景 | 修订近景 |
|---|---|
| ![铜屋面端盖遮住整扇圆窗](examples/chapel-before.png) | ![屋顶端面后收，露出石框与窗面](examples/chapel-after.png) |

两图均来自 Next 同一机位的离线几何预览。蓝色表示原生窗面。实际室内、反射和夜景需进入游戏复核。在模型检查册里搜索 `StPauls`，点“三维复核”和“近看入口圆窗”，切换原件、候选及三档细节。见[几何与投影检验](REPORT-DESIGN.md#礼拜堂入口圆窗)。

## 最短校验路径

### 从 GitHub 获取完整 ZIP

在 [GitHub CLI](https://cli.github.com/manual/gh_api) 已登录且可以读取该仓草稿的电脑上，把 [fetch_download.py](fetch_download.py) 和 [join_download.py](join_download.py) 放在同一目录。使用 Python 3.11，无需安装 Python 依赖。先在 PR 复制所需 ZIP 的完整 SHA-256，选择一个已有的本地输出目录。以下是两种独立选择，第二列参数要换成对应的 64 位摘要。

```sh
python fetch_download.py Dashboard REVIEW_SHA256 --output DOWNLOADS
python fetch_download.py Chicago CHICAGO_SHA256 --output DOWNLOADS
```

选 `Dashboard` 可取全部模型、三维页和证据。该包的摘要在 Next PR 内单列，同一 PR 中的 `Next` 摘要仅用于礼拜堂单仓包。也可以指定 `Columbia`、`Penn` 或 `Skybridge`。两个建筑版本的 `StPauls` 要分开导入。草稿只有具备相应仓库权限的用户可见，参加复核无需发布草稿。

此命令使用 [Releases 列表](https://docs.github.com/en/rest/releases/releases#list-releases) 与 [Release 附件](https://docs.github.com/en/rest/releases/assets) 的读取接口，按 100 条分页。它只向 GitHub 发出 GET 请求。GitHub CLI 负责认证，请勿把凭据放在命令行参数里。按分卷校验并直接写入同一临时文件，无需在本地再保留一套分卷。网络中断时在同目录重跑原命令，程序会先复核已写入的字节。整包 SHA-256 通过后才会生成正式 ZIP，并保留已有同名文件。遇到不同内容的同名文件或损坏的断点，请换一个空目录保留现场。

### 使用已下载的文件

在本目录运行，变量名用实际路径替换。取自 Git 的 `QUALITY` 指向对应仓库的 `quality/20261226`。分卷表与数字后缀分卷必须在同一目录。合并前从草稿或 PR 单独取得整包 SHA-256。单个 ZIP 跳过第一条命令。

```sh
python join_download.py FILE.zip.parts.json SHA256
python delivery.py QUALITY FILE.zip
python replay.py verify QUALITY/payload Ready/PROJECT
python review_bundle.py verify CS2-Campus-Review-20261226.zip REVIEW_SHA256
```

末条用于五仓合包。上述校验使用 Python 3.11 标准库。项目包会对照 Git 索引验证文件集合与内容，并复查随包说明和 QA 表。合包要先对照外部摘要，再核对包内清单。未知来源的 ZIP 不应直接解压。

核对整个项目包需要本目录的工具和对应仓库的质量目录。只想从 ZIP 取出一件模型时，使用下一节的四个文件即可。离线选取和整包核验都不需要原始 FBX。

Git 中的 `payload/changes.zip.partNNN` 按 `payload/index.json` 的顺序重组。芝大使用 4 MiB，哥大首块和宾大前四块复用原有的 16 MiB 内容，后续采用 4 MiB，Next 与连桥用 16 MiB。尾块按实际长度记录。Releases 草稿中的完整项目 ZIP 有自己的卷表，两类文件不能混用。

五仓合包 ZIP 约 2.42 GB，解压后约 2.90 GB。自动下载和解压放在同一磁盘时建议预留 6 GB，手工合并还要保留一套分卷，建议预留 9 GB。尽量使用短路径。Windows 上两个下载工具都在同卷校验后重命名，保留已有文件。在其他系统上选择支持硬链接的目标文件系统，防止在校验期间覆盖新出现的同名文件。

若只有 Git 增量和原始字节，另安装 `zstandard==0.25.0`。输入根目录应包含 `reference/`，Next 等还用 `separated/`。目标路径必须尚不存在。

```sh
python replay.py restore QUALITY/payload INPUT NEW_OUTPUT
python replay.py verify QUALITY/payload NEW_OUTPUT
python assembly_option.py CHICAGO_QUALITY Ready/Chicago Tower NEW_GROUP
```

第三条可单独为芝大重建一个指定位置的楼群，包含跨目录共享贴图。原位修订只能整组使用。可用组名和变换见 `assembly-poses.csv`。直接使用 `QA/assembly-ready.zip` 时无需执行脚本。不要把这套网格复制回独立件。

### 单独取出一件或多件模型

195 组中有 141 组的 `settings.json` 引用其他目录的 PNG。逐件去重后共 626 次跨目录引用。哥大 9 组、宾大 45 组、芝大 71 组、天桥 16 组。56 件的模型名与末级文件夹名不同。直接复制同名文件夹容易漏件。

合包的 `texture-bindings.csv` 共 2,925 行，逐档列出 5 种逻辑贴图名。1,628 行使用 `sharedAssets`，其中 991 行跨目录。全部 1,305 张 PNG 都有引用。特别注意天桥仓中有 8 张图只被其他目录的模型使用。不要按当前目录中是否有模型使用该贴图来清理文件。

[asset_subset.py](asset_subset.py) 支持单仓 ZIP 和五仓合包。把 `FILE.zip` 和 `SHA256` 换成所选包的路径和外部核对的完整摘要。下面以共用贴图的两件宾大模型为例。列出模型后，按原大小写填写一个或多个模型名，`PENN_PICK` 是尚不存在的目录。

```sh
python -B asset_subset.py FILE.zip SHA256 Penn --list
python -B asset_subset.py FILE.zip SHA256 Penn PENN_PICK NA_QuadBaldwinW_3x3 NA_QuadBishopWhite_4x3
```

程序先核对整个 ZIP，再按索引校验三档主体、子网格、设置和 15 个逻辑贴图名对应的实际文件。保留 `PENN_PICK/Ready/Penn` 内的目录关系，包含共享贴图的其他目录也要一起保留。工具只拷贝所需文件，保留原来的引用，不带入其他模型的 FBX。输出 `selection.json` 记录本次选择和每个文件的摘要。对 Columbia 还会附带 `CREDITS.md`。本操作仅供独立件试导入，芝大指定楼群用上一节的整组方案。

合包的 `selection/` 目录内含 `asset_subset.py`、`pack.py`、`replay.py`、`texture_bindings.py`。单仓 ZIP 不含工具，可以从这个目录或本仓同时取出四个文件，在 Python 3.11 中离线运行。

## 从原始资料复算

### 环境

使用两个隔离环境，避免把 Blender 自带的 NumPy 与几何计算依赖混在一起。Windows x64 实测使用 CPython 3.11、Node 24 和 npm 11。预览生成另需 Node 工具和 Chromium。下列安装在已有虚拟环境中执行，`B` 是单独的空运行时目录。离线查看已生成的复核包无需安装这些工具。

```sh
python -m pip install -r requirements.txt
python -m pip install --target B -r blender-requirements.txt
python -m playwright install chromium
npm --prefix viewer ci
python -m unittest discover -s . -v
```

脚本使用 Git 历史与实际 LFS 数据。请预先取齐相应提交和清单涉及的对象。LFS 指针本身无法作为贴图或网格。Blender 进程用 `python -I` 运行，关闭脚本自动执行，并将用户配置、脚本和临时目录隔离在工作目录内。只打开可信的源场景。处理大批量时可给 `blender_check.py` 加 `--limit 44`。返回码 12 代表该批完成但仍有待处理项，重复同一命令至成功。返回码 2 表示存在失败，需要查看证据。

### 输入目录

以下按复算顺序列出各阶段。用实际值替换大写占位符。以下路径请使用绝对路径，尤其是 Node 构建命令会切换到查看器源码目录。`WORK` 是新工作根，`P` 是表中第一列的短名，`REPO` 是该仓库的本地路径，`REV` 取该仓来源提交，`LFS` 下有 `objects/`。下列例子以共享 LFS 对象库为例，各仓使用自己的缓存时传对应路径。保留 `WORK/P` 这一层，代码按目录名区分检查对象。

1. 先执行 Next 的基础命令，再执行其余仓。Columbia 的附加参数为 `--supplement WORK/Next/reference`，用于核对原始字节。Chicago 额外使用 `--campus-base CAMPUS`。其余项目不加这两个参数。
2. Chicago 需要独立的原始校园目录 `CAMPUS`，包含历史场景与导出。另设 `HISTORY` 存历史还原。Penn 的早期屋顶版本单独复算。保留原有授权资料与校验值，不能只靠预览图复建。
3. 对照 `source-ledger.json` 核实每个项目的修订来源。部分下载和单项调试不能产生完整验收结论。

```sh
python pack.py REPO REV WORK/P --lfs LFS
python legacy.py REPO REV WORK/P LFS
python variants.py REPO WORK/P LFS
python archives.py REPO WORK/P LFS
```

`legacy.py` 用于 Chicago 以外的仓库。Penn 需要在运行 `variants.py` 之前执行 `python -I prior_roof.py B PENN_REPO LFS WORK/Penn`。Columbia 的 `archives.py` 也加 `--supplement WORK/Next/reference`。Chicago 用以下命令替换上面的通用段。

```sh
python pack.py CHICAGO_REPO REV WORK/Chicago --lfs LFS --campus-base CAMPUS
python campus_layers.py CHICAGO_REPO REV CAMPUS HISTORY
python november.py CHICAGO_REPO REV WORK/Chicago --blend-dest HISTORY/november
python variants.py CHICAGO_REPO WORK/Chicago LFS --history HISTORY --campus CAMPUS
python archives.py CHICAGO_REPO WORK/Chicago LFS --base CAMPUS --history HISTORY
```

Chicago 的来源提交仍缺 `Rosenwald_GeologistMotto` 的主模型、LOD1、LOD2 和 BaseColor。当前 `pack.py` 在此返回 2。只有 `inputs.json`、`recovery.json` 与 [scope.py](scope.py) 固定的提交、成员摘要和四条缺失记录完全一致时，才可在下一阶段使用 `--withhold-rosenwald-prop`。整件隔离，包括已有的 4 张贴图与设置。找到原件后，另建工作目录，用 `pack.py --supplement SOURCE` 核对逐文件哈希并重新评估全量构建。恢复后使用同一个固定提交和清单，省略隔离参数，要求 `recovery.json` 已完整且无缺项。构建时会复核该件目录内全部九份原件的字节。`RosenwaldWalker` 是另一栋建筑。

已对照芝大的 [wave6 来源](https://github.com/YansongG-HKU/UChicago-Campus-CS2-Assets/tree/699f37093bc78d1172a2c880853b0f6d20cf1a0f/texture-optimization/20261224/wave6)。增量 ZIP 的 `SOURCE-MEMBERS.json` 和 `CANDIDATE-MEMBERS.json` 为这四个文件列出了相同的逐件 SHA-256，增量本身没有这些数据。除原始雕塑包和芝大整合输入包外，如果找到 SHA-256 为 `893bbd1ba3e2203ccabf55dfb8257809bc70e27c3faa9fe4f392f2581296f38d` 的完整优化候选，也可用 `--supplement` 尝试逐项核对。归档摘要仅是线索，仍以实际字节为准。

### 其他草稿中的模型

三校还保留独立的实验导出。它们可能改动同一面、占地或贴图坐标，不能按文件名覆盖当前候选。另用 `sibling_audit.py` 读取固定的 Git 树并核对旧输入。此步骤不写入 `Ready`。固定提交、口径和实测覆盖范围见[历史导出检查](SIBLINGS.md)。

```sh
python sibling_audit.py CHICAGO_REPO CHICAGO_REPO WORK/Chicago PROOF/Chicago-other.json
python sibling_audit.py COLUMBIA_REPO CHICAGO_REPO WORK/Columbia PROOF/Columbia-other.json
python sibling_audit.py PENN_REPO CHICAGO_REPO WORK/Penn PROOF/Penn-other.json
python sibling_register.py Chicago CHICAGO_REPO CHICAGO_REPO PROOF/Chicago-other.json WORK PROOF/Chicago-versions.csv
python sibling_register.py Columbia COLUMBIA_REPO CHICAGO_REPO PROOF/Columbia-other.json WORK PROOF/Columbia-versions.csv
python sibling_register.py Penn PENN_REPO CHICAGO_REPO PROOF/Penn-other.json WORK PROOF/Penn-versions.csv
```

### 建模与回读

在每个项目分别运行下列命令。当前 Chicago 的第一条须追加上述排除选项。中间主体仅供比对，必须与当前输出目录分开。每个结果写入对应项目，完整回读保留清单、失败项及 SHA-256。

```sh
python pipeline.py P WORK/P WORK/Ready/P --save-bodies WORK/Bodies/P
python assessment.py WORK/P WORK/Ready/P
python transparency.py WORK P
python exposure.py WORK P
python preview.py WORK/P WORK/Ready/P WORK/originals/P --before
python preview.py WORK/P WORK/Ready/P WORK/previews/P
python -I blender_check.py WORK/P --runtime B --ready WORK/Ready/P
```

Columbia 与 Penn 另运行 `python -I blender_check.py WORK/P --runtime B --lfs LFS`。下列城市特有步骤需在组合复核前完成，两组图片共用同一个 `WORK/assemblies` 目录。

```sh
python -I blender_check.py WORK/Chicago --runtime B --history HISTORY --base CAMPUS
python -I assembly_points.py WORK/Chicago --runtime B --history HISTORY --base CAMPUS
python assemblies.py WORK/Chicago WORK/Ready/Chicago WORK/assemblies
python assembly_finish.py WORK Chicago
python joint_points.py WORK
python -I blender_check.py WORK/Chicago --runtime B --joints
python bridges.py BRIDGE_REPO WORK/Skybridge WORK/Ready/Skybridge
python bridge_assembly.py WORK/Skybridge WORK/Ready/Skybridge WORK/assemblies
python assembly_finish.py WORK Skybridge
python sites.py WORK NEXT_REPO COLUMBIA_REPO PENN_REPO
```

### 证据、复核页面与打包

在工作根外另选新的 `PROOF` 目录。`CACHE` 为三维预览的独立暂存目录，`SCREENS` 用于保存离线页面测试结果。每个项目分别运行前四条。比较时同时绑定修订前主体、首轮结果、最终文件、贴图和组合坐标。校验清单与原始提交不对应时检查会中断。

```sh
python perspective_audit.py WORK P WORK/Bodies/P PROOF/P-views.json
python finish_audit.py WORK/P WORK/Bodies/P WORK/Ready/P PROOF/P.json --perspectives PROOF/P-views.json
python source_ledger.py WORK/P QUALITY/source-ledger.json --check
python replay.py verify QUALITY/payload WORK/Ready/P
```

三维组合页生成时，`bridge_paths.py` 从 11 座天桥和已安放的道具计算三档桥面与上方距离，输出 `Skybridge/bridge-paths.csv` 和 `Skybridge/bridge-paths.json`。侧距、坡度和有下层板面的细缝见[复核方法](REPORT-DESIGN.md)。

远景窗面已在主体修订后重新核对。仅移除在双精度与三种单精度组合下均完全位于同一不透明封闭构件内的窗面。14 份 `_LOD2_Win` 合计减去 1,017 个三角形，近中景不随此步变化。检查 [逐栋输入和输出摘要](window-cull.json)及三个仓库 `validation.json` 的 `culled_windows`。哥大与宾大均使用 `-r4.zip` 的分卷。请同时保留 [window_cull.py](window_cull.py) 和 [window-cull.json](window-cull.json) 供 `delivery.py` 核对。

三维页面另有整栋视线表 `window-sightlines.csv`。所有 144 栋带原生窗建筑的三档文件逐面检查，包含前方半米内没有障碍的窗面。按编号定位可以查看已验证的方向，也可以查看没有找到开口的面。未找到开口时不根据采样结果删除几何。方法和限制见[窗面复核](REPORT-DESIGN.md#哪些远景窗面可以去掉)。

两套礼拜堂均[恢复入口圆窗](REPORT-DESIGN.md#礼拜堂入口圆窗)。近、中景保留原有窗面，远景按近景补齐对应面及室内 UV。三档的 `chapel_oculus` 在各自 `validation.json` 中，窗面编号从 0 开始。Next 单件下载选 `-r3.zip`。保留 [oculus.py](oculus.py) 供校验。

在三维页生成时，`pane_contacts.py` 会从候选 FBX 计算窗面与主体的非共面交线，并输出 `window-crossings.csv`。按三角形对累加。窗框等有意穿过窗面的构件也会计入。页面每档可定位最长的 256 条，详见[检查方法](REPORT-DESIGN.md)。

三维页和 `ground.csv` 复查四个建筑仓的三档接地和底面变化。页面的参考网格可切换为四个方向的 5% 坡面，需在游戏中对照预设验收。

复核页面提供 `editor-trials.csv`。表格沿用[三校试导入记录](https://github.com/YansongG-HKU/UChicago-Campus-CS2-Assets/blob/5434040ef384c4aa4258e3028c03aa3b13fd28c5/candidates/three-campus-portable/editor-20261227-dd886d1/tests.csv)的双向视距、平地与坡地日夜检查、碰撞、保存重载及证据列，增加项目、变体、预设与本次文件清单摘要。本批交付与旧表对应不同的导出，未继承试验结果。表中共 240 项。195 件单体、29 组装配、6 组接缝替换、5 个地面方案及 5 件灯具各有独立记录。灯具的 13 个光源按局部米制坐标核对。

可选的 [trial_review.py](trial_review.py) 适合交接时复查填表结果。它从已知 SHA-256 的原 ZIP 读取空表，核对每个试验的模型目录、项目清单和上下文摘要。私有记录、存档和截图留在本地。用 Python 3.11 在本工具目录运行以下命令，替换文件名和摘要。`LOCAL_RECORD` 应是复核包外尚不存在的目录。

```sh
python trial_review.py CS2-Campus-Review-20261226.zip REVIEW_SHA256 --prepare LOCAL_RECORD
python trial_review.py CS2-Campus-Review-20261226.zip REVIEW_SHA256 --audit LOCAL_RECORD/editor-trials.csv --evidence-root LOCAL_RECORD
```

只在副本填写。各行可以重排，前九列保留原值。沿用历史表的 `NOT_RUN`、`PASS`、`FAIL`、`BLOCKED`。八项中有失败则 `status` 写 `FAIL`，其次是 `BLOCKED`。不适用时在该项写 `N/A`、空格和原因，汇总时保留为待人工复核的 `BLOCKED`。其余未测完的写 `NOT_RUN`，八项均通过才写 `PASS`。全部未测的行保留空白证据。遇阻时可填 `BLOCKED 具体原因`，或在 `evidence` 中指向阻断说明。失败可以写 `FAIL 档位和观察点` 并附实机记录。一行中只要有通过或失败项就要保留全部七个证据字段，不接受 `NOT_RUN` 等占位值。时间取本批日期 2026-12-26 起至检查时的 UTC，例如 `2026-12-29T13:04:05Z`。

可省略 `--evidence-root` 只检查表格。指定目录时，`evidence` 和 `import_log` 分别指向其中的观察记录和导入日志，用相对路径和正斜线。工具拒绝空文件、目录跳转和两项内容相同的情况。多行共用同一观察文件、无法识别 PNG、JPEG 或 WebP 文件头、日志扩展名超出 `.log`、`.txt`、`.json`、`.jsonl`、`.csv` 时列出试验号留给人工检查。允许多项共用同一导入日志。文件头不能证明截图内容。核对存档标识、日志语义、截图及实机表现仍由复核者负责。准备副本成功返回 0。核查时，格式或引用有误返回 1，尚有未通过项、未检查本地文件或需要核对重复证据和格式时返回 2，全部填写通过且本地证据文件核对完成才返回 0。返回值不代表游戏认证或发布授权。

单件、替换件、摆放数据与各自回读完成后，`import_precision.py` 生成 `precision.csv` 和 `normals.csv`。接着用与回读相同的隔离环境对五个项目分别执行 `point_review.py`，芝大还需先完成 `blender_check.py --joints`。此步从磁盘重新导入并比较分离法线与顶点平均结果。聚合时校验每件 FBX 摘要、版本、三角形数和最小点积，并输出 `point-averaging.csv`。见[角点法线](REPORT-DESIGN.md#角点法线)。

使用 `delivery.py` 核验现成下载时保留 [normal_table.py](normal_table.py)、[corner-normals.json](corner-normals.json) 及同目录其余校验模块。哥大、宾大、芝大三仓的修订包附带角点表，Next 与连桥的独立包保持原始核验范围。五仓合包提供全部 1,136 份 FBX 的角点记录和平均法线风险。

用 `python replay.py make WORK/P WORK/Ready/P NEW_QUALITY/payload` 生成一套新索引时，请先用 `source_ledger.py` 在新目录生成对应来源清单，再运行 `python release_evidence.py WORK P NEW_QUALITY PROOF/P.json`。添加该版的 README 和适用的署名后，可用 `python delivery.py NEW_QUALITY NEW.zip --build-from WORK/Ready/P` 打包。新版本需要重新验收，不能沿用旧版摘要。

```sh
node viewer/build.mjs WORK/spatial
python orbit.py WORK CACHE Next Columbia Penn Chicago Skybridge
node viewer/validate.mjs WORK/spatial
python contours.py WORK Next Columbia Penn Chicago Skybridge
python import_precision.py WORK Next Columbia Penn Chicago Skybridge
python -I -B point_review.py WORK Next --runtime B
python -I -B point_review.py WORK Columbia --runtime B
python -I -B point_review.py WORK Penn --runtime B
python -I -B point_review.py WORK Chicago --runtime B
python -I -B point_review.py WORK Skybridge --runtime B
python model_report.py WORK Next Columbia Penn Chicago Skybridge --with-orbit --with-contours --finishes PROOF
python check_page.py WORK SCREENS
python check_orbit.py WORK SCREENS
python review_bundle.py build WORK REPOS CS2-Campus-Review-20261226.zip
```

`REPOS` 是以上五个仓库的父目录，每个仓库使用原仓名，且 `quality/20261226` 必须与此次输出一致。发布后如发现差异，保留原始输入、旧提交和旧下载包，在新目录复算，比较同一来源下的前后结果。不要用新模型覆盖正在使用的工程。
