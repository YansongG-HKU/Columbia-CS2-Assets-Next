# 首批单体导入路线

目标：先交一个可手放的校园装饰原型，白天能从地面辨出入口和塔/穹顶，夜间窗光不糊成整片。先不承诺教学、图书馆或访客模拟。Next 目前是接续仓，未迁入旧二进制、没有可导入资产或游戏验收；下表对照旧仓离线记录，不是对 Next 新模型的实测。

| 优先级 | 旧仓与原内部名 | 旧记录（Base LOD1 / LOD0；LOD2 三角面） | 接手动作 |
|---|---|---|---|
| 1 | [St. Paul's Chapel](https://github.com/YansongG-HKU/Columbia-CS2-Assets/tree/main/StPaulsChapel) · `NA_StPaulsChapel_4x6` | 15,571 / 22,655 = 68.7%；616 | 单体和体量较小，先对照入口、穹顶及灯笼；主网格 LOD0、LOD1 各一处零面积面需定位，重做独立副本 LOD1 并在 LOD2 保留剪影 |
| 2 | [Low Memorial Library](https://github.com/YansongG-HKU/Columbia-CS2-Assets/tree/main/LowMemorialLibrary) · `NA_ColumbiaLowLibrary_13x10` | 50,407 / 108,415 = 46.5%；726 | 查 13×10 手放地块与阶梯前场；注意 4 个旧 LOD0 零面积面；先排除雕塑二进制，保留权利与署名记录 |
| 3 | [Butler Library](https://github.com/YansongG-HKU/Columbia-CS2-Assets/tree/main/ButlerLibrary) · `NA_ButlerLibrary_11x7` | 67,698 / 107,847 = 62.8%；376 | 定向优化 LOD1；复查 4 个旧 LOD0 零面积面、柱廊/门洞和铭文字腔，避免用降低贴图掩盖结构问题 |

比对的是主网格，不能把窗/玻璃三角面算进去再与推荐阈值比较。上述 50%（应低于）和远档 500 三角面只是导入前项目参考，不是 Editor 的硬性判定。地块数字不是 `Spawnable` 许可；先做可手放。源工程中的共享纹理键、combined/split 并存是历史布局，不直接作为导入包。新导入目录同一身份只供一次扫描，主 FBX 与每档单独命名，`_Win`/`_Gls` 按需作为独立同枢轴子件出包。不要把窗平面故意敞开当作实体破面，也不要把 LOD 值等同运行时成本。

1. 区分接管旧身份和并存候选。身份未查证时用独立测试工程，在私有记录保留 seed/旧包哈希；不把原工程或运行时缓存覆盖。源/导入源/证据/交付彼此分离。Low 的 Alma Mater 雕塑由旧仓标注 CC BY 4.0，其第三方来源与修改须单独保留；权利未清的原包或参考模型不回迁。
2. 空 Blender 场景回读以核对尺寸、入口方向、枢轴、LOD 和同图复用。先缩至一个 Chapel 样件，按 [建筑管线](https://cs2.paradoxwikis.com/Asset_Pipeline:_Buildings) 核对特殊件 UV 和用途；贴图 PNG 尺寸/Alpha 与遮罩通道语义单独验收。
3. Editor 验收：记录游戏/编辑器构建、日志与 SHA-256。查导入清单、根 prefab、材质/LOD 引用、可摆放和保存重开。按固定机位在目标游戏再查白天入口、黄昏窗光、远景 LOD、摆放/选择/拆除与冷启动存档；通行或实际运营不在首批承诺范围。
4. 构建候选包以后分别核对 `.cok` 与 `.cok.cid` 的字节及 SHA-256，在支持的结构查 CRC 和依赖，再隔离实放。不要把结构校验当作已加载或授权发布。

当前证据：旧仓文字与设置可读；Next 的贴图、导入、根 prefab、游戏和包全部未测。本轮不迁入旧模型、不发布。
