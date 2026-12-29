# 其他分支中的试验模型

这是对三个独立草稿的只读比较。当前交付由 `quality/20261226/source-ledger.json` 与 `payload/index.json` 确定。为避免把同一建筑的多轮调整重复计入总数，分支试验结果单列，不加入 `Ready` 或组合替换目录。

## 对照范围

取三个草稿固定提交中的增量，并按 [共享基础包](https://github.com/YansongG-HKU/UChicago-Campus-CS2-Assets/tree/5434040ef384c4aa4258e3028c03aa3b13fd28c5/candidates/three-campus-portable/patches) 还原。以表中的提交号为截止点。此前已检查 801 个目录版本。本次按 2026-12-29 19:24 UTC 获取的分支清单再核对 87 个增量，覆盖 9 个新增版本。

| 明细 | 独立草稿提交 | 建筑 | 目录版本 | 文件组合 | 增量 | FBX | PNG | JSON |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [Chicago](versions/Chicago.csv) | [9dc98ecb259a](https://github.com/YansongG-HKU/UChicago-Campus-CS2-Assets/tree/9dc98ecb259ab99bedd6343eea9fede49e6ab8da) | 88 | 483 | 396 | 1795 | 1343 | 794 | 88 |
| [Columbia](versions/Columbia.csv) | [f81afd2586bc](https://github.com/YansongG-HKU/Columbia-CS2-Assets/tree/f81afd2586bc3e09ab13909491bea7f7f8b005b1) | 19 | 154 | 152 | 927 | 456 | 590 | 20 |
| [Penn](versions/Penn.csv) | [e2fb8b1c82a0](https://github.com/YansongG-HKU/Penn-CS2-Assets/tree/e2fb8b1c82a0d0b981a6f6c6dbe905dc5e17d157) | 46 | 173 | 164 | 941 | 612 | 937 | 46 |
| 合计 | | 153 | 810 | 712 | 3,663 | 2,411 | 2,321 | 154 |

目录版本按建筑和试验目录计数，含共享基础包。文件组合对相同相对文件名和相同内容摘要的完整文件集去重。右侧三列按各仓内不同文件 SHA-256 计数。每一行的 `ready_name` 与实际交付目录用同一建筑名匹配。核对每个当前 FBX 的字节、档位和构件合计后，153 栋建筑的中景主体均小于近景的一半，远景主体均不超过 500 个三角面。

## 面数与几何

| 仓库 | 两项均符合 | 只超中景 | 只超远景 | 两项都超 | 有面数提示的建筑 | 有几何提示的版本 |
|---|---:|---:|---:|---:|---:|---:|
| Chicago | 328 | 20 | 129 | 6 | 70 | 10 |
| Columbia | 14 | 97 | 3 | 40 | 18 | 7 |
| Penn | 0 | 155 | 0 | 18 | 46 | 5 |
| 合计 | 342 | 272 | 132 | 64 | 134 | 22 |

中景达到近景一半即触发 `mid`。远景超过 500 个三角面触发 `far`。窗片等子网格计入整件值，主体预算单独判断。468 个目录版本触发至少一项。几何提示指有关联 FBX 出现零面积 UV、零法线、朝向反转或重复面，可能与面数提示重合。仅比较文件不判断各历史试验的视觉表现。

| 对照案例 | 独立草稿的主体三档 | 本次候选的主体三档 |
|---|---:|---:|
| [Regenstein Library 屋面和上亮窗](https://github.com/YansongG-HKU/UChicago-Campus-CS2-Assets/tree/9f803080d6c5f8d11c7adb5ffd3307ac46ef5fe7/candidates/20261229-regenstein-roof-seams-and-transoms) | 52,972 / 27,944 / 499 | 50,907 / 22,850 / 500 |
| [Crerar Library 悬挑和天窗](https://github.com/YansongG-HKU/UChicago-Campus-CS2-Assets/tree/9f803080d6c5f8d11c7adb5ffd3307ac46ef5fe7/candidates/20261229-crerar-cantilever-and-skylights) | 14,036 / 7,170 / 448 | 18,438 / 8,142 / 282 |
| [Penn Museum 窗洞和屋顶](https://github.com/YansongG-HKU/Penn-CS2-Assets/tree/0140b430a036eddea90b8a70297f935c4e84d173/candidates/20261229-window-returns-and-drum-roofs) | 5,178 / 4,186 / 498 | 5,416 / 2,707 / 500 |
| [Havemeyer Hall 主体 UV](https://github.com/YansongG-HKU/Columbia-CS2-Assets/tree/a05a385653b67e7ca124524afe6d63e0c56d6311/candidates/20261229-small-primary-uv) | 72,504 / 40,260 / 500 | 72,704 / 36,258 / 497 |
| [BartlettHall](https://github.com/YansongG-HKU/UChicago-Campus-CS2-Assets/tree/b8f66d52dd301c417c41f76f05e6e3e29bac9c88/candidates/20261229-bartlett-piers-and-turrets) | 63,091 / 38,643 / 500 | 60,245 / 30,122 / 500 |
| [BurtonJudsonCourts](https://github.com/YansongG-HKU/UChicago-Campus-CS2-Assets/tree/b8f66d52dd301c417c41f76f05e6e3e29bac9c88/candidates/20261229-burton-judson-arcade-and-eaves) | 161,305 / 42,255 / 499 | 161,407 / 42,357 / 500 |
| [MansuetoLibrary](https://github.com/YansongG-HKU/UChicago-Campus-CS2-Assets/tree/b8f66d52dd301c417c41f76f05e6e3e29bac9c88/candidates/20261229-mansueto-sided-grid) | 76,629 / 11,645 / 500 | 76,395 / 6,026 / 490 |
| [PresidentsHouse](https://github.com/YansongG-HKU/UChicago-Campus-CS2-Assets/tree/b8f66d52dd301c417c41f76f05e6e3e29bac9c88/candidates/20261229-presidents-house-portals) | 5,688 / 3,936 / 412 | 5,810 / 2,214 / 229 |
| [QuadrangleClub](https://github.com/YansongG-HKU/UChicago-Campus-CS2-Assets/tree/b8f66d52dd301c417c41f76f05e6e3e29bac9c88/candidates/20261229-quadrangle-club-coping-and-lights) | 26,262 / 8,918 / 488 | 26,339 / 8,996 / 498 |
| [AveryHall](https://github.com/YansongG-HKU/Columbia-CS2-Assets/tree/f81afd2586bc3e09ab13909491bea7f7f8b005b1/candidates/20261229-avery-stair-rails-and-lights) | 26,237 / 14,781 / 498 | 26,293 / 13,145 / 500 |
| [StPaulsChapel](https://github.com/YansongG-HKU/Columbia-CS2-Assets/tree/f81afd2586bc3e09ab13909491bea7f7f8b005b1/candidates/20261229-chapel-balusters-and-curbs) | 22,201 / 15,337 / 497 | 22,712 / 11,355 / 500 |
| [FranklinField](https://github.com/YansongG-HKU/Penn-CS2-Assets/tree/e2fb8b1c82a0d0b981a6f6c6dbe905dc5e17d157/candidates/20261229-franklin-field-arches-and-bowl) | 17,652 / 10,632 / 500 | 17,652 / 8,814 / 500 |
| [BillingsHospital 南侧台阶与院落](https://github.com/YansongG-HKU/UChicago-Campus-CS2-Assets/tree/9dc98ecb259ab99bedd6343eea9fede49e6ab8da/candidates/20261229-billings-courts-and-south-stair) | 196,025 / 60,635 / 498 | 196,448 / 42,208 / 500 |

两列对应独立的导出记录，不能据此认定左侧的造型或贴图修改已移植到右侧。若要采用其中一版，先复核受影响的面，再重新测量设置、UV、窗面、轮廓和组合坐标。

表中最后九行是本次新增的导出。BurtonJudsonCourts、MansuetoLibrary、QuadrangleClub 和 BillingsHospital 的主体满足两项面数条件。另五组中景达到或超过近景一半。九组当中没有与当前候选完全相同的三档主体。仅有预算合格或模型同名不足以替换整组。该批新增目录中没有 `Rosenwald_GeologistMotto` 的所缺原件。

BillingsHospital 的十个增量还原为六份 FBX 和四张远景贴图。两版的三档窗片各 5,186 面。含窗中景从本次候选的 47,394 面增至试验版的 65,821 面，增加 18,427 面。含窗远景只相差两面。试验版的六份 FBX 采用不同的格式号，三个主体还带预览媒体。应先按各自的源工程分别检查南侧台阶、入口和院落遮挡，不能从一版的报告推断另一版已通过。

## 硬边与角点

上一批新增的 88 个版本中，48 个比较了逐点平均法线。参考[芝大硬边试验](https://github.com/YansongG-HKU/UChicago-Campus-CS2-Assets/tree/9f803080d6c5f8d11c7adb5ffd3307ac46ef5fe7/candidates/20261229-chicago-point-normals-a)，一个控制点可能对应不同面的多个着色法线。试验拆分了部分点编号。将这些差异和本批 FBX 的实际导入问题分开计数。

当前候选保留原控制点顺序。对原三角形角点检查着色法线与几何法线的夹角，在哥大、宾大和芝大共修订 29 个 FBX。详见[角点法线](REPORT-DESIGN.md#角点法线)。表中历史朝向提示仍沿用原始的面平均判据，以便复算原记录。

## 按文件统计的提示

| 仓库 | 预览媒体 | 格式号 | 内部名 | 材质 | 读取警告 | 零面积 UV | 零法线 | 朝向反转 | 重复面 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Chicago | 781 | 1084 | 76 | 0 | 18 | 0 | 4 | 1 | 2 |
| Columbia | 265 | 456 | 237 | 220 | 3 | 14 | 0 | 3 | 0 |
| Penn | 331 | 612 | 248 | 244 | 0 | 2 | 0 | 3 | 0 |

同一份 FBX 可以出现在多列。格式号仅检查是否采用本批使用的 7500。预览媒体表示含纹理或视频连接。两者都无法单独证明游戏导入失败。几何提示集中在以下建筑的部分导出中。

- Chicago 的 MansuetoLibrary、MitchellTower、RegensteinLibrary、SaiehHall、UniversityHighSchoolModern。
- Columbia 的 AveryHall、DodgeHall、HamiltonHall、LowMemorialLibrary、MathematicsHall、PupinHall。
- Penn 的 QuadSpeakman、VanPeltLibrary、WistarInstitute。

另有哥大旧目录 `candidates/20261120-uris-swatch-tangent/residual-source-summary.json` 在第 745 行无法按严格 JSON 解析。此历史文件未用作当前模型来源，也未改动原草稿。

## 怎样复算

从仓库获取下列提交及其对应的普通 Git 对象。需要的基础贴图与模型来自已完成来源恢复的三个 `WORK/P` 目录。命令见[共用工具说明](README.md)。程序使用 Git 对象校验与存档中的逐文件 SHA-256 核对，未运行这些分支的构建脚本。若字节、依赖图或压缩结果不符，停止该次复算。不能把同名文件当成相同版本。

初始 153 个建筑组来自芝大分支的 `candidates/three-campus-portable`。逐个还原跨目录贴图引用和配置，匹配 FBX 路径、贴图与设置的来源摘要。随后检查三个固定版本下 `candidates/2026122*` 中的 Zstandard 增量，包含特定拼接姿态的 Baker Dining 选项、Earl Hall 加长阶梯选项与三组宾大原生窗面试验。同一个文件可能被多个试验引用。每个增量按其所在位置核对，解码后的内容按 SHA-256 在各仓内去重。

每个 FBX 由 ufbx 独立读取，不请求外部媒体。统计三角面、法线、UV、重复面、命名和预览材质等项目。PNG 检查文件结构，JSON 重新解析。记录中的提示使用本批次较严格的判据，部分试验有意保留原始贴图连接或不同的 FBX 版本。未对所有历史方案逐一运行 Blender、Editor、深层自交或多视角检查。

完成 [README 复算步骤](README.md#其他草稿中的模型) 后，对照下表的 SHA-256。摘要针对 UTF-8、LF 原始文件。复核 CSV 的 `family_sha256` 是按相对文件名排序的文件摘要字典的紧凑 JSON 摘要。`ready_bodies_sha256` 是按近、中、远顺序排列的三个当前主体 SHA-256 字符串数组的紧凑 JSON 摘要。`identical_body_tiers` 只标出主体 FBX 字节完全相同的档位。当列为空时仍可能具有相同的可见造型。

| 仓库 | 复算 JSON | 明细 CSV |
|---|---|---|
| Chicago | `222225ab7d2a0d78bbde7708b6d8d501f2a69c8f2fc7b9ef8403082fef5a71e6` | `cbf3c4e7af7e42e674bf1e296350784422da4b191e3f0dc08e2b050b36830978` |
| Columbia | `001aad04f6041d8b47caa2d66c5e9aec1abcbe6fac58320ffb0d4ddd67f29f5f` | `20b8c1d95c371b64db346699a45e6db4db9781c9b3555daeafdf518099b5e59d` |
| Penn | `1a14f863230b4a6e3aee4d6afbf0a43f749d54d7742e04ffe6cb2f8e315a04e3` | `6ac47cfa27ba67fce0dec65c23062537feb0e3b95eb4498e59bca08eeb2c1051` |
