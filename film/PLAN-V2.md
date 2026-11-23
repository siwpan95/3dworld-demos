# PLAN-V2：从"视频项目"到"能力平台"

> 2026-11-23 13:15。起因：全哥指出我把"技法"做成了"画作"。
>
> 原话："我要的不是一幅画，而是这幅画的技法，可你却把整幅画原样搬到了新画板上。"
>
> 这份计划改的就是这件事：**让 94 个模块的本领真的被调用，视频只是它跑出来的证据。**

## 0. 项目重新定义

| | 旧定义（我做的） | 新定义（你要的） |
|---|---|---|
| 目的 | 产出一部 799 秒的片子 | **建一个能调用 94 个模块本领的平台** |
| 12 幕的角色 | 产品本身 | **能力的演示用例** |
| 成功标准 | 好不好看 | **每个模块的核心代码被执行，且输出影响了画面** |
| 失败模式 | "像但不对" | "能跑但没被调用" |

**一句话**：以前我是导演，用手工道具重演 12 个场景；
现在要当工程师，**让引擎自己的器官跳起来**。

## 1. 架构

```
worldwright/                      ← 新项目（不是 film/ 子目录）
  capabilities/                   ← 能力层：每个能力一个包装，对应一个引擎模块
    render/  csm.py soft_shadow.py volumetrics.py dof.py motionblur.py oit.py reflect.py
    geom/    terrain.py clipmap.py voxel.py pointcloud.py gltf.py
    sim/     physics.py rigid.py fieldext.py ca.py
    behave/  fsm.py bt.py fov.py wfc.py lsystem.py dungeon.py
    material/proctex.py texproj.py spectrum.py sdf2d.py
    audio/   adaptive.py fusion.py
    anim/    skin.py skeleton.py
  world/                          ← 编排层：能力组合成场景（12 个区）
  render/                         ← 渲染层：framegraph 编排所有 pass
  deliver/                        ← 产出层：相机 / 时间 / 编码
```

**关键约束（写进代码，不靠自觉）**：
- 每个 `capability` 必须声明它包装的**引擎模块路径**
- 未声明的能力**不能进场景**
- 每个能力必须实现 `stats()`，返回"被调用次数 / 上次调用时间 / 产出了什么"

## 2. 能力调用协议

```python
class Capability:
    name: str          # 'csm'
    module: str        # 'world3d.engine.csm'  ← 必须是真实存在的模块
    produces: str      # 'shadow_map'          ← 进管线的哪个槽位
    def setup(self, ctx): ...
    def update(self, t, scene): ...
    def params(self) -> dict: ...              # 可热调的参数（schema）
    def stats(self) -> dict: ...               # 调用计数、输出统计
```

**注册表在启动时自检**：
- `module` 路径 import 不到 → **启动失败**（不允许"静默没接上"）
- `produces` 无人消费 → 警告
- `stats()['calls'] == 0` 但场景声明了依赖它 → **渲染时报错**

这三条是为了根除我这半天踩的"静默失效"：**能力没接上就炸，而不是画出来像那么回事**。

## 3. 分阶段（每阶段的验收都是"调用证据"）

| 阶段 | 接哪些能力 | 验收物（你能亲眼验的） | 估时 |
|---|---|---|---|
| **V0** 平台地基 | 注册表 + 自检 + stats | `python -m worldwright.capabilities --list` 列出全部已接能力与所在模块；故意写错一个模块路径 → 启动失败 | 4h |
| **V1** 渲染 pass | csm / soft_shadow / volumetrics / dof / motionblur / oit / reflect | 同一机位 7 组开关前后对比图；`stats` 显示各 pass 的调用次数与耗时 | 12h |
| **V2** 物理与模拟 | physics / physics3d / blocks / compute / gpu_cull | 第 VIII 幕碎块**真的落下**（附轨迹 CSV：t / xyz / 是否接触）；gpu_cull 的剔除数 vs CPU 剔除数 | 10h |
| **V3** 逻辑行为 | fsm / behavior_tree / fov / wfc / lsystem / dungeon / curves / noise_vec | 第 III 幕 NPC 的状态转换日志（idle→walk→look 的时间戳）；wfc 生成的街网图；lsystem 的树骨架 | 10h |
| **V4** 材质 | proctex / texproj / spectrum / sdf2d | 第 III 幕立面贴图（程序化窗格）；第 V 幕晶体的色散（光谱分光）；片尾字卡（2D SDF） | 8h |
| **V5** 音频 | adaptive_music / audio / fusion | **画面参数驱动音乐**：同一段画面，改雾浓度 → 音乐的和声变化（附参数快照 + 频谱图） | 6h |
| **V6** 编排 | orchestration / timeline / replay / serialize / perf | 场景可存盘/回放；`perf` 面板显示每能力耗时 | 6h |

**合计 56h。** 每个阶段结束时：能力的 `stats()` 必须非零，且它的输出能在成片里指出具体帧。

## 4. 12 幕怎么变

不是重做，是**换实现源**：

| 幕 | 现在（手搓） | 之后（调能力） |
|---|---|---|
| 02 地脉 | fBm 高度图 + 雾 | `terrain_clipmap` + `csm` + `reflect`（水面 `water`） |
| 03 城邦 | 网格 box | `town`（Voronoi）+ `wfc`（街网）+ `lsystem`（植被）+ `proctex`（立面）+ `fsm/bt`（NPC）+ `csm` |
| 04 机械 | box + IK 臂 | `skin` + `skeleton` + `gltf` + `soft_shadow` |
| 05 晶体 | lathe 双锥 | `sdf2d`/raymarch + `spectrum`（色散）+ `oit` + `dof` |
| 06 洞窟 | 元胞 heightfield | `ca` + `dungeon` + `volumetrics`（火把光） |
| 07 群 | boids | `boids` + `gpu_cull` + `motionblur` |
| 08 体 | 静态堆叠 | `physics`（真刚体）+ `blocks`（破碎） |
| 09 场 | 正弦流线 | `curves` + `noise_vec` + `compute`（GPU 流场） |
| 10 虚空 | 球 + billboard 光柱 | `volumetrics`（真射线步进）+ `pointcloud`（星尘）+ `dof` |
| 11 回环 | torus | `oit` + `replay`（回放上一轮） |

**每一行都对应"哪个模块被调用"。**

## 5. 和现有资产的关系

| 资产 | 怎么处理 |
|---|---|
| 12 个生成器 `film/gen/*.py` | **保留**，改成"调 capability"而不是"直接建 geometry" |
| `scene.json` / `shot.json` | 保留（描述层不变） |
| `world.py`（12 区合并） | 保留 |
| 成片（799s） | 保留为"旧版基线"，新平台产出 v2 |
| 音频（799s WAV） | 保留；V5 之后改为 adaptive_music 驱动 |
| 引擎 0.9.1 | 继续反哺（V1-V6 会暴露引擎侧的缺口） |

## 6. 不做什么

- ❌ 不在 V0-V6 之前做实时漫游（`PLAN-REALTIME.md` 已分析：会把骨架暴露得更明显）
- ❌ 不追求每幕"惊艳"——追求**每个能力都被执行过**
- ❌ 不重写引擎（只补"入口"）

## 7. 最终验收：一张表

平台完成时，要能生成这样一张表（自动生成，不是手写）：

```
模块                  能力              调用次数    影响帧（举例）
engine.csm            级联阴影          23,970     全片
engine.volumetrics    体积光            2,400      第 X 幕 17880-20280
logic.physics3d       刚体               4,800      第 VIII 幕
logic.fsm             NPC 状态机        12,000     第 III 幕
logic.wfc             街网生成          1          第 III 幕（生成一次）
engine.proctex        立面贴图          118        第 III 幕
engine.spectrum       色散              24         第 V 幕
engine.adaptive_music 自适应音乐        799,000 样本 全片
...
```

**这张表满 94 行，"全链路打通"才算完成。**
不是"片子好看"，是"每个器官都跳过了"。
