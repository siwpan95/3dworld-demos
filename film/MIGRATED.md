# 本项目已迁出

**2026-11-23 13:40。`film/` 不再是活跃项目。**

## 迁到哪

| 项 | 值 |
|---|---|
| 本地 | `D:\projects\repos\worldwright` |
| 远程 | **https://gitee.com/siwpan/worldwright** |
| 首个 tag | **v0.0.1**（M0 起点） |
| 首个提交 | `a0c800c` |

已用 `git clone` 验证远程：29 个文件、README 与目录结构完整。

## 为什么迁

原位置是 `3dworld-demos/film/` —— **demos 的子目录**。这个位置本身就是错的：

| | 3dworld-globe | 这里的 film |
|---|---|---|
| 代码量 | 30 py / **7917 行** | 23 py / **4031 行** |
| 仓库地位 | **独立仓 / 投资组合分级 ①** | demos 的子目录 |
| 定位 | 引擎应用样例 | （被我当成了"出片脚本"） |

而 film **全部落实后应该比 globe 大 4~6 倍**（12 个 globe 级别的区域 + 一套
94 模块的能力调度层）。**挂在 demos 下，等于宣告它只是个附属品**——
过去 10 小时所有"急于出片"的决策，都是从那个位置长出来的。

## 什么留下了

| 资产 | 位置 | 用途 |
|---|---|---|
| 12 个生成器 | 已复制到 `worldwright/regions/` | 起点（仍是"手搓几何"，待重构） |
| `world.scene.json` / `world.shot.json` | 留在 `film/scenes|shots/` | 旧世界层基线 |
| 799s 成片 | `film/out/worldwright_world.mp4` | **基线**，新平台产出 v2 后对比 |
| `AUDIT.md` / `CAPABILITY-MAP.md` / `PLAN-V2.md` / `RETRO.md` | 留在 `film/` | **审计与教训，历史记录** |
| `film/gen/*.py` | 原样保留 | 已废弃，仅作参考 |

## 新仓的路线（M0-M5）

**建模优先，出片最后**：能力底座 → 渲染材质 → 模拟行为 → 区域建模 →
世界编排 → 出片。顺序不可颠倒。

详见 `worldwright/README.md`。
