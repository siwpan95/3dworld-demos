# 《裂境 / Riftward》B 档 Vertical Slice — 一页计划

> 2026-11-25 ｜ 目标：一条能玩 10 分钟的“真 3D 地形 + 3D FOV + 具体 GLTF 怪物”竖切。
> 不做 26 层 Roguelike（`brogueward` 已覆盖），不做完整技能树/联机/最终美术。

## 0. 事实核对（避免重复造轮子）

- **FOV/可见性：不止一个实现，别再手搓**：
  - `examples/blockworld.py:477 _raycast`：**3D 体素 DDA（Amanatides & Woo）**，带 `reach` 与法线返回，是最接近 FOV3D 需求的现成件；
  - `world3d/games/fps/kernel.py:236 cast_ray` + `examples/rayhold.py`：同算法的 **2D DDA**，用于墙距/视线判定；
  - `world3d/logic/fov.py:49 compute_fov`：2D recursive shadowcasting（`visible_through`），
    `brogueward` 消费（`examples/brogueward.py:639`），并有“slope 窗口会绕射、需直线复检”的实测坑；
  - `kkrieger_demo.py` 只有 59 行入口，`fov=62` 是相机参数，不是可见性 FOV。
  → **`fov3d` 只做“多射线扇面 + 缓存 + 明暗三态”，射线本体复用 blockworld 的 DDA**；
    遮挡复检复用 `brogueward` 的语义，不新写 raycaster。
- **寻路**：`core/pathing_core` 已有 2D A* 与代价口径；扩展 3D 26 邻接即可，不重写 A*。
- **TRPG**：`D:/projects/repos/an-engine/allin_engine/trpg` 是 MIT，数值表参照 SRD 5.1
  （CC-BY-4.0）；裁 `dice / data / attributes / derived / equipment` 纯逻辑复用，
  骰子、属性、装备、伤害表不手搓。需在 `NOTICE` 与 `docs/借鉴记账.md` 登记。
- **怪物资产**：当前 `gltfward` 默认是 Khronos **Fox**，不是狼；暗黑式地图也不该用狼/狐狸。
  改用 **KayKit Skeletons（CC0，4 种骷髅）+ Gobkit Free（CC0，429 个 GLB）
  + Quaternius Ultimate Monsters（CC0，50 种动画怪物）**；资产不直接入库，
  下载脚本 + SHA-256 + 许可记录。

## 1. 范围

- 1 层 **真 3D 体素洞穴**：32×32×16，至少 3 个 z 层，有竖井/悬垂/上下分层。
- **3D FOV**：上下左右全方向，半径 12；墙后不漏光，抬头能看到洞顶。
- **怪物池 10+ 种（3 档）**：骷髅兵 Minion/Warrior/Mage/Rogue（KayKit）；
  兽人 Legionary/Archer/WarShaman/WarbandChampion（Gobkit human006）；
  亡灵精英 TombMummy/StitchedBrute/WerewolfCaptain（Gobkit human011）。
  全部真实 GLTF 骨骼动画（idle/walk/attack/dead）；不使用狼/狐狸。
- 1 个波次 + 1 个精英结算；12 件词缀装备；掉落/背包/技能点各一条最小闭环。
- 等距/斜俯视相机，WASD 移动、鼠标指向攻击，种子可复现。

## 2. 复用 vs 手写

| 类别 | 复用（已有实现） | 本 demo 新增 |
|---|---|---|
| 地形 | `logic/voxel.cave_occupancy` 生成 3D 占用；`build_cave_mesh` / `cave_mesh_greedy` 出网格；`voxel_rgb` 上色 | 洞穴分层参数、竖井/房间标记、体素碰撞提取 |
| FOV | **`blockworld._raycast` 的 3D 体素 DDA + `logic/fov` 的 shadowcasting + `brogueward` 的直线遮挡复检** | `logic/fov3d.py` 只写“多射线扇面 + 缓存 + 明暗三态”，射线本体复用 DDA，不新写 raycaster |
| 寻路 | **`core/pathing_core` 的 A* 结构、代价与防斜穿墙角规则** | `logic/pathing3d.py`：3D 26 邻接 + 竖向代价 |
| 角色/战斗 | **`allin_engine.trpg` 的 `dice / data / attributes / derived / equipment`（MIT）** | 一层 `TrpgCombatAdapter`：把角色属性/装备/伤害接到实时战斗，不重写数值系统 |
| 掉落/背包/技能 | **`core/loot_core` 权重/保底/词缀 + `core/inventory_core` + `core/skills_core`** | 12 件 ARPG 词缀表（内容数据，不手写抽取算法） |
| 怪物 | **`engine/gltf.GLTF` + `engine/skin` + `gltfward` 的 GLB 加载/动画切换** | 每实例 skin/clip 状态（否则 6 只怪同步摆臂）、怪物 AI、受击/死亡、精英光环 |
| 渲染 | `Renderer` + `OrbitCamera` + PBR/IBL | 等距跟随、命中飘字、掉落光柱、FOV 明暗三态 |
| 音频/回放 | `engine.audio.SfxPlayer`；`logic/replay` 的种子/动作记账 | 攻击/受击/拾取音效映射；10 分钟录像对账 |

## 3. 验收数字（本机 @SIWPAN，1280×720）

| 项 | 目标 | 验证方式 |
|---|---|---|
| 地形 | 32×32×16，≥3 z 层，竖井/悬垂可见；网格 < 40k 三角 | `cave_stats` + 网格统计 + 截图 |
| 3D FOV | 半径 12 精确模式 ≈ 87ms、半径 8 ≈ 14ms（本机实测）；移动时刷新 + 每帧查表 O(1)；与暴力射线一致率 100%；无穿墙漏光 | headless 断言 + `--bench-fov` |
| 3D 寻路 | 32×32×16 单次 < 50ms；可达性与洪水填充一致 | `test_pathing3d` + 随机 100 图 |
| 怪物 | 10+ 种 / 3 档；首波 6 只 + 1 精英；GLTF 7 clip 正常；6 怪独立 clip 相位；AI ≤ 6ms/帧 | 资产校验 + 帧计时 + 相位断言 |
| 帧率 | 稳态 ≥ 55fps；p1 ≥ 45fps；最慢帧 ≤ 33ms | `--bench 5` |
| 掉落 | 12 词缀 / 3 稀有度；1000 次 rolls 分布偏差 ≤ 2% | 种子固定 + 分布断言 |
| 复现 | 同 seed + 同动作序列，终局状态逐位一致 | `--flag record/replay` 对账 |
| 内容量 | 1 层 / 3 类房间 / 1 波 / 1 精英 / 10 分钟循环 | 人工试玩 + 计时 |

## 4. 资产与许可

- **怪物资产源（已联网核对）**：
  - **KayKit Skeletons**：CC0，GLB/glTF，Minion/Warrior/Mage/Rogue；官方包 6.35 MiB，
    SHA-256 `2e3e1107009fcb1ff4b2bccfe91c7e823264e267f20124438916f21a2d6b8e6f`。
  - **Gobkit Free**：CC0，429 个 `.glb` / 41 包，机器清单 `https://gobkit.com/api/free`；
    实测下载 `OrcLegionary.glb`（481,520 B）与 `TombMummy.glb`（559,852 B），
    经 `GLTF.load` 载入成功：`skins=1`、7 个 clip（Attack/Death/Hit/Idle/Special/Run/Walk）。
  - **Quaternius Ultimate Monsters**：CC0，50 个动画怪物，glTF/FBX/OBJ/Blend，作为经典怪物补充。
- **资产管线**：`assets/monsters/manifest.json` 只存 curated 模型 URL / 许可 / SHA-256；
  `scripts/fetch_monsters.py` 按清单下载到 `assets/monsters/cache/`（gitignore），
  校验 `glTF` magic + SHA；仓库只提交清单与许可文本，不提交第三方原始 GLB。
  `--smoke`/CI 缓存缺失就跳过 GLTF 用例，不联网硬跑。
- **TRPG 数据**：`allin_engine.trpg` 代码 MIT；`data.py` 数值参照 SRD 5.1（CC-BY-4.0），
  必须在 `NOTICE` 保留 Wizards of the Coast 署名与许可链接。
- 地形零外部贴图：`voxel_rgb` / `solidtex` 现算；音效 `SfxPlayer` 合成。

## 5. 里程碑

1. **M1 地形 + FOV3D + 寻路3D**：抽 `blockworld._raycast` 的 DDA 复用，接 `logic/fov` 的遮挡语义；扩展 `pathing_core` 到 3D，headless 断言先绿。
2. **M2 怪物池 GLTF + 等距相机 + 体素碰撞**：骷髅/兽人/亡灵 10+ 种能走、能追、能被看见；
   每实例独立 skin/clip，6 只同屏不同步。
3. **M3 战斗 + 波次 + 掉落 + HUD**：TRPG 数值 + `loot_core` 接通，10 分钟循环可玩。
4. **M4 种子回放 + 性能**：`--bench` 达标，录像对账。

**明确不做**：26 层、完整技能树、联机、最终美术、全量 68 demo 回归（新增全跑 + 抽查 5 条）。


## 6. 当前进度（2026-11-25）

| 优先级 | 内容 | 状态 |
|---|---|---|
| P0 | `assets/monsters/manifest.json` + `scripts/fetch_monsters.py`；11 只 Gobkit GLB 全部下载并通过 `GLTF.load` | ✅ 已入仓 |
| P1 | `logic/dda.py` + `logic/fov3d.py`；复用 blockworld 3D DDA；8 项断言，r8≈14.2ms / r12≈86.7ms | ✅ 已入仓 |
| P2 | `logic/pathing3d.py`；26 邻接 + 3D 防斜穿；8 项断言，洞穴寻路≈15.9ms | ✅ 已入仓 |
| P3 | 每实例 clip ✅ + 6 怪同屏 spike ✅（`docs/monster_spike.png`）+ 洞穴行走 spike ✅（`docs/cave_walk_spike.png`：跟随相机 + 球体碰撞 + FOV HUD） | ✅ 完成 |
| P4 | 三条神经能力对照 ✅（`docs/neural_triptych.png`）+ B 场景材质接入 ✅（`docs/monster_spike_neural.png`：SR 地面 / 降噪背墙 / 阴影贴片） | ✅ 完成 |
| P5 | 玩家路径冻结；30-way FFA + 高度场地形主验证 ✅（23fps）；幸存者实验到 600s Boss；不发版 | ⏸ 验证态 |

> 引擎侧 P1/P2 已发 **0.9.9**；`gltf_anim` 属于 **0.9.10 未发版**（PyPI 最新 0.9.9）。
> P3 的 6 怪同屏 spike：`experiments/monster_spike.py`，截图 `docs/monster_spike.png`。
> P3 的洞穴行走 spike：`experiments/cave_walk_spike.py`，截图 `docs/cave_walk_spike.png`。
> P4 的神经能力对照：`experiments/neural_triptych.py`，截图 `docs/neural_triptych.png`。
> P4 的 B 场景接入：`experiments/monster_spike.py --neural`，截图 `docs/monster_spike_neural.png`。
> P5 的战斗/掉落：`experiments/monster_spike.py --fight`，截图 `docs/monster_spike.png`。
> P5 的 Boss 波：`experiments/monster_spike.py --wave 3 --fight --shot`。
> P5 的怪物内战：`experiments/monster_civil_war.py`，截图 `docs/monster_civil_war.png`（无玩家 3v3，击杀 +1SP）。
> P5 的平衡台：`experiments/civil_war_sim.py --matches 200`；裸装 A42.5/B57.5，A+1dmg 70.0%，B+2dmg 5.5%。
> P5 的 Boss 1v6：`experiments/monster_civil_war.py --boss --shot`；300 场约 Boss 56% / 六怪 43%。`docs/monster_boss_vs_six.png`。
> P5 玩家路径：`experiments/riftward_play.py` / `riftward_survivors.py` 保留为实验，不再投入内容；幸存者自动跑到 600s Boss 出生、621s 阵亡。
> P5 主验证：`experiments/monster_civil_war.py --ffa`（30 只独立实例 + 高度场地形自由大乱斗），截图 `docs/monster_ffa.png`；本机 1280×720 约 21–23fps。
> 全部实验入口/截图见 `docs/experiments_index.md`；未完成项见 `docs/riftward_未完成清单.md`。
