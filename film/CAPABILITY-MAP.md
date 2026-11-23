# 能力地图：94 个模块，film 用了 15 个

> 2026-11-23 13:05。这份文件回答的不是"片子像不像"，而是**"引擎的哪些本领被真的调用了"**。
> 判定标准只有一条：**模块的核心代码被执行过，且它的输出影响了画面**。
> 「用 box 拼出类似的东西」不算——那是临摹，不是调用。

## 0. 统计口径

| 项 | 数 |
|---|---|
| engine 模块 | 58 |
| logic 模块 | 36 |
| 合计 | **94** |
| film 实际 import | **15**（16%） |
| 其中"深度使用"（输出真的进了画面） | **约 9**（10%） |

film 引用的 15 个：`camera / env / particles / renderer / scene_build / shaders /
shot / water / boids / ca / choreography / noise / town / waves / app`

**没被调用的 79 个**，按能力域列在下面。每一条都标了"它该在哪一幕用"——
这是"打通"的待办清单，不是"遗憾清单"。

## 1. 渲染 pass（14 个，用了 3）

| 模块 | 本领 | 用了吗 | 该用在哪 | 现在用什么冒充 |
|---|---|---|---|---|
| `csm` | 级联阴影贴图 | ❌ | 第 II/III 幕的地形与建筑投影 | 单级 shadow（引擎默认） |
| `soft_shadow` | 软阴影（PCSS） | ❌ | 第 IV/VIII 幕 | 硬阴影 |
| `volumetrics` | 体积光（射线步进 + 阴影采样） | ❌ | **第 X 幕** | billboard 光柱（P2 做的） |
| `dof` | 景深 | ❌ | 第 V 幕微距、第 XII 幕 | 无 |
| `motionblur` | 运动模糊 | ❌ | 区域间飞行过渡 | 无 |
| `oit` | 顺序无关透明 | ❌ | 第 V/XI 幕的晶体与环 | 普通 alpha |
| `reflect` | 平面反射 | ❌ | **第 II 幕水面** | 无（水已撤） |
| `proctex` | 程序化贴图 | ❌ | 第 III 幕建筑立面 | 纯色 |
| `texproj` | 贴花投影 | ❌ | 第 III/VI 幕 | 无 |
| `sdf2d` + `sdf2d_glsl` | 2D SDF 渲染 | ❌ | 第 V 幕字卡、片尾 | 无 |
| `spectral_glsl` + `spectrum` | 光谱/色散 | ❌ | **第 V 幕晶体** | 三色分配 |
| `framegraph` | 帧图（pass 编排） | ❌ | 全片 | 硬编码 pass 顺序 |
| `postfx` | 后处理框架 | ✅ | — | — |
| `targets` | 渲染目标 | ✅ | — | — |

## 2. 几何与地形（8 个，用了 2）

| 模块 | 本领 | 用了吗 | 该用在哪 |
|---|---|---|---|
| `geometry` | 11 种 builder | ✅ 100% | 全部 |
| `terrain_clipmap` | 地形 clipmap LOD | ❌ | 第 II 幕远景（现在 80×80 一张图） |
| `terrain_lod` | 地形 LOD | ❌ | 同上 |
| `greedy_mesh` | 贪婪网格（体素减面） | ❌ | 第 VI/VIII 幕 |
| `voxel_mesh` | 体素网格 | ❌ | 第 VIII 幕 |
| `pointcloud` | 点云 | ❌ | 第 I/X 幕星尘（现在 40 个球） |
| `baked_mesh` | 烘焙网格 | ❌ | 第 IV 幕金饰 |
| `gltf` | glTF 加载 | ❌ | 第 IV 幕道具 |

## 3. 物理与模拟（7 个，用了 0）

| 模块 | 本领 | 该用在哪 |
|---|---|---|
| `physics` | 刚体碰撞 | **第 VIII 幕**（现在静态堆叠） |
| `logic/physics3d` | 3D 物理 | 第 VIII 幕 |
| `fixedstep` | 定步长积分 | 物理/群集 |
| `logic/blocks` | 方块物理（Minecraft 式） | 第 VIII 幕 |
| `compute` | 计算着色器 | 粒子/流场 GPU 化 |
| `gpu_cull` | GPU 剔除 | 大场景（682 节点的剔除现在在 CPU） |
| `logic/ca` | 元胞自动机 | ✅ 第 VI 幕 |

## 4. 逻辑与行为（11 个，用了 2）

| 模块 | 本领 | 该用在哪 |
|---|---|---|
| `fsm` | 有限状态机 | **第 III 幕 NPC** |
| `logic/behavior_tree` | 行为树 | **第 III 幕 NPC** |
| `logic/fov` | 视野/可见性 | 第 III 幕 |
| `logic/dungeon` | 地牢生成 | **第 VI 幕**（现在是直线通道） |
| `logic/wfc` | 波函数坍缩 | **第 III 幕街网** |
| `logic/lsystem` | L-System | **第 III 幕植被** |
| `logic/curves` | 曲线/样条 | 第 IX 幕流线（现在是正弦） |
| `logic/noise_vec` | 矢量噪声 | 第 IX 幕流场 |
| `logic/replay` | 回放 | 第 XI 幕 |
| `logic/events` | 事件总线 | 编排 |
| `logic/town` | Voronoi 街区 | ⚠️ 试过，缺路面 |

## 5. 动画与角色（4 个，用了 0）

| 模块 | 本领 | 该用在哪 |
|---|---|---|
| `skin` | GPU 蒙皮 | **第 IV 幕**（现在只有 4 条 IK 臂） |
| `logic/skeleton` | 骨骼 | 第 IV 幕 |
| `logic/animation` | 动画混合 | 第 IV 幕 |
| `logic/choreography` | 编舞 | ✅ 用了（但只做相机编排） |

## 6. 音频（6 个，用了 0）

| 模块 | 本领 | 该用在哪 |
|---|---|---|
| `adaptive_music` | 自适应音乐 | 全片（现在是一次性合成 WAV） |
| `audio` | 音频管线 | 全片 |
| `logic/fusion_audio` | 音频融合 | 过场 |
| `logic/kkrieger_audio` | 程序化音乐 | 第 IV 幕 |
| `logic/liminall_audio` | — | 第 X 幕 |
| `logic/nordic_audio` | — | 第 II 幕 |

**关键差别**：现在的配乐是"离线合成 799 秒 WAV"，**与画面没有任何数据交换**。
`adaptive_music` 的价值是"画面参数驱动音乐"——那才是"音频能力被调用"。

## 7. 场景与编排（8 个，用了 6）

| 模块 | 本领 | 用了吗 |
|---|---|---|
| `scene` / `scene_build` | 场景描述 | ✅ |
| `shot` | 运镜 | ✅ |
| `particles` | 粒子 | ⚠️ 引擎里用过，成片没配 |
| `water` | Gerstner 水 | ⚠️ 失败撤回 |
| `special` | 专用节点 | ✅ P0 做的 |
| `volumetric` | 光柱 | ✅ P2 做的 |
| `orchestration` | **编排** | ❌ **这个模块名就是答案** |
| `timeline` | 时间轴 | ⚠️ 部分 |

## 8. 交互与工具（8 个，用了 1）

| 模块 | 本领 | 该用在哪 |
|---|---|---|
| `picking` | 射线拾取 | 交互（若做实时） |
| `hud` | HUD | 实时漫游的调试信息 |
| `fonts` | 字体 | **片尾字卡** |
| `rid` | 资源 ID | — |
| `serialize` | 序列化 | 场景存盘 |
| `perf` | 性能计数 | 实时 |
| `pipeline`/`pbr`（`shaders`） | 主着色 | ✅ |
| `mathkit` | 数学 | ✅ 隐式 |

## 9. 这张表说明什么

**94 个模块里，真正被"执行并影响画面"的只有 9 个。**

剩下的 85 个里：
- 有些是**基础设施**（framegraph、serialize、perf），可以不直接"上画面"，
  但应该在**架构里被用到**（现在连架构都没用它们）；
- 有些是**核心能力**（csm、volumetrics、dof、physics、fsm、wfc、lsystem、
  proctex、spectrum、skin、adaptive_music），**每一个都对应一幕的"该有的样子"**。

**所以"奇美拉"的准确描述是**：拿 11 个 builder 拼了 12 个场景，
把 85 个模块晾在一边。**形似，但不是能力。**

## 10. 什么叫"能力被调用"（判定标准）

以第 III 幕城邦为例：

| 级别 | 做法 | 判定 |
|---|---|---|
| ❌ 临摹 | `for row/col: box(...)` | 不用任何 demo，是手搓 |
| ⚠️ 半调用 | 调 `generate_town()` 拿 ward 多边形，但仍用 box 填充 | 调了算法，但输出被降维 |
| ✅ 调用 | 调 `generate_town()` + `build_streets()` + `wfc` 街网 + `lsystem` 植被 + `proctex` 立面 + `csm` 投影 | 能力的输出**直接决定了画面** |

**只有第三行算"打通"。** 现在 12 幕里，没有一幕达到第三行。
