# Columbia CS2 Assets — Next

哥伦比亚大学校园建筑的 Cities: Skylines II 资产续作仓库。

前期项目：[Columbia-CS2-Assets](https://github.com/YansongG-HKU/Columbia-CS2-Assets)。本仓库独立承接后续开发，不覆盖或改名原仓库。

## 后续计划

- 整理模型命名、尺寸、坐标与材质规范。
- 制作与优化 LOD，开展贴图烘焙及检查。
- 完成资产导出与 Editor 导入验证，记录检查结果。

## 当前状态

仓库初始化阶段；Editor 与游戏内验证尚未完成。本仓库中的计划与准备工作不代表资产已被游戏接受或达到发布标准。

本次初始化不迁移旧模型文件；资产收录与许可证另行确认。

## 导入前：首件验证

先看 [首件范围和验收表](docs/editor-pilot.md)。把新导出的单一资产复制到全新暂存目录后，用 Node.js 18+ 检查平铺目录、项目四种贴图槽、可读 PNG 头、遮罩 Alpha 类型和同目录共享。不要对原始树、历史包或游戏目录运行；项目检查不是通用 CS2 限制。

```bash
node tools/preflight-import.mjs --self-test
node tools/preflight-import.mjs ../staging/NA_StPaulsChapel_4x6 NA_StPaulsChapel_4x6
````

命令只读：通过仅表示暂存结构满足本仓项目约定，未解码图像/验证 PNG CRC、未解析 FBX、未验证材质语义、Editor 或游戏。不能用于证明正式发布合格。
