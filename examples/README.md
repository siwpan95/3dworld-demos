# examples — 单文件 3D 示例与工具集

> **目录名沿革**：本目录原叫 `demos/`，2026-10-14（P2-3）改名为 `examples/` —— 引擎项目里
> 这些是**示例与仓库工具**，不是产品本体。历史文档里若见 `demos/`，按 `examples/` 读。

每个示例都是**独立可跑的单文件脚本**，共用 `world3d/platform/app.py` 里的 `DemoApp`
骨架（窗口 / DPI / 命令行 / HUD / 截图 / 暂停；P2-1 起真身在此，旧路径 `examples/_harness.py`
是薄兼容层），不改变主工程 `core → engine → logic → presentation` 的分层约定。

## 统一用法

```bat
python examples\<名字>.py                  正常运行
python examples\<名字>.py --smoke [秒]     冒烟：N 秒后自动关闭（默认 2.0）
python examples\<名字>.py --shot           按时抓帧写 docs/ 后自动关闭
python examples\<名字>.py --size 960x540   指定窗口尺寸
python examples\<名字>.py --fps 30         指定逻辑刷新率
python examples\<名字>.py --duration 12    覆盖演示循环时长
python examples\<名字>.py --bench 5        基准：跑 5 秒，打印真实帧率统计后退出
python examples\<名字>.py --flag NAME      演示专属开关（可逗号并列，见下表）
```

**关于 `--bench`**：它会自动关掉 vsync，并且把 pyglet 的窗口重绘节流
（`pyglet.app.run(interval=...)`，默认 1/60）也关掉 —— **后者才是"59.9 fps"
的真正来源**。不关它，量到的永远是 60。输出形如：

```
[bench] frames=2327 span=4.00s fps mean=582.1 median=609.2 p1=369.6 worst_frame_ms=3.78 jank_gt20ms=0.0%
```

均值会被偶发快帧拉高，**看 p1（1% 慢帧下界）和最慢帧**才知道卡不卡。

批量验收（冒烟 + 截图 + 退出码，逐个串行跑真实 GL 窗口）：

```bat
python scripts\verify_demos.py                     全部
python scripts\verify_demos.py --smoke-only        只跑冒烟
python scripts\verify_demos.py --bench 3           真实帧率（每个 demo 3 秒）
python scripts\verify_demos.py --only boids,water  只验指定 demo
```

## 清单

| demo | 时长 | 演示的技术点 | 截图 |
|------|------|--------------|------|
| `demoscene_tunnel.py` | 24s | **纯片元着色器**：极坐标隧道、程序化面板、行进光带、色散/扫描线/暗角 | `demo_tunnel_a/b.png` |
| `raymarch_sdf.py` | 32s | **SDF 光线步进**：球/盒/环 smooth-min 融合、软阴影、AO、地面反射雾 | `demo_raymarch_a/b.png` |
| `particles_gpu.py` | 30s | **原生实例化**（`vertex_list_instanced`）：数万粒子的位置/颜色全在顶点着色器里算 | `demo_particles_a/b.png` |
| `solar_system.py` | 60s | **层级变换 + 轨道力学 + 相位视角**：UV 球体、土星环、月球绕地、实例化小行星带 | `demo_solar_a/b/c.png` |
| `terrain_flyover.py` | 48s | **程序化几何 + 渐进重建**：值噪声 fBm、分层着色、烘焙光照、换种子不冻画面 | `demo_terrain_a/b.png` |
| `voxel_terrain.py` | 36s | **体素面剔除**：只生成暴露面、`H` 对照全局面数、`R` 换种子重建 | `demo_voxel_a/b.png` |
| `water_waves.py` | 40s | **顶点着色器动画**：Gerstner 波位移 + 解析法线、菲涅尔天空、CPU/GPU 共用一套波函数 | `demo_water_a/b.png` |
| `boids.py` | 45s | **逻辑层纯数学 + 实例化渲染**：Reynolds 群集，着色器按速度定向 | `demo_boids_a/b.png` |
| `shadow_map.py` | 30s | **两趟渲染 / render-to-texture**：R32F 离屏深度图 + 3×3/5×5 PCF 阴影 | `demo_shadow_a/b.png` |
| `minecraft_style.py` | 48s | **程序化像素材质 + 昼夜统一光照 + 实例化下落方块**：五幕短片（日出飞越 / 村庄 / 建造 / 生物 / 日落入夜点灯），23 种 16×16 贴图启动时现算 | `demo_mc_dawn/build/mobs/dusk.png` |
| `engine_showcase.py` | 24s | **引擎综合巡礼**：PBR/IBL、Bloom、SSAO、实例化、视锥剔除、拾取、物理、性能面板、场景序列化 | `engine_showcase_01/02.png` |
| `material_lab.py` | 30s | **新建模 × 新素材**：车削/管扫/环面结 + 程序化 PBR 纹理（拉丝/大理石/电路板等 5 套） | `material_lab_01/02.png` |
| `nordic_saga.py` | 60s | **《诺德之境》**：上古卷轴风格程序化动画（雪原遗迹/巨龙/龙语古墙 + 程序化配乐） | `nordic_01..06.png` |
| `scene_walker.py` | 交互 | **可漫步场景（交互化）**：S1 场景 JSON → 第一人称物理漫步（固定步长抗卡帧）+ 马尔可夫演出变体 + 拾取/E 互动 + **限时挑战（T 键）与跨幕转场结算卡**（音乐张力阶梯 COMBAT_LOW→HIGH）+ SFX/自适应 BGM + 场景热重载 | `scene_walker_01.png` |
| `blockworld.py` | 交互 | **方块世界 · 可交互版**（voxel_terrain × minecraft_style 结合）：第一人称漫步/跳跃 + **DDA 准星拾取 + 左键挖/右键放 + hotbar(1-6)** + **区块化网格重建**（16 列/块，边界邻块同步；实测编辑 ≈11ms）+ 程序化像素图集与昼夜 | `blockworld_01.png` |
| `kid_a_walker_3d.py` | 交互 | **KID-A WALKER 3D**（arcade 伪 3D 重制为真 3D）：41 个房间模版 → 区块无限走廊 + **能量/碎片/传送门/暗室** + 区域驱动调色与程序化配乐（ZoneSynth 风格）+ 发光踢脚线走廊美学 | `kid_a_3d_01..03.png` |
| `scene_viewer.py` | 工具 | **场景查看器（非定时演出）**：加载 `--file` 指定的场景 JSON 并实时渲染，改文件即热重载（坏 JSON 会被拒绝、保留旧场景）——「LLM 场景生成工作流」的"看"这一端；**未声明 `SHOTS`，批量验收跳过截图阶段**；`--flag orbit` 相机自转（8°/s）—— 自演示/录成片用 | — |
| `mountain.py` | 观察式 | **《山》**（致敬 David OReilly 的 Mountain）：复用 terrain_flyover 噪声管线生成**悬浮孤峰**（顶/底两面在边界闭合）+ 片元级动态光照昼夜交替 + 云/雨/雪气象轮替 + 坠落物体与生长植物 + 哲学独白叠层 + **人格测验答案嵌进生成参数**（N 键）+ 键盘钢琴（A~K 即时合成五声音阶）+ 流星撞击崩解重生（C 键） | `mountain_day/dusk.png` |
| `rayhold.py` | 交互 | **《迷堡枪影 / Rayhold》**（P1-③ 射线 FPS，机制致敬 Wolfenstein 3D / Doom）：**程序化随机迷宫**（递归回溯 + 12% 编织，种子可复现）+ **全屏片元着色器 SDF 光线步进**（墙 / 地板 / 敌人 / 光弹 / **拾取悬浮球 / 出口金色呼吸光**在同一场景，迷宫距离场与命中判定同源）+ hitscan 射线枪 + 2 种敌人状态机（近战游荡者 / 远程哨卫投光弹）+ 弹药与医疗拾取 + aim trainer 式手感（**hitmarker 命中/击杀标记、−/= 灵敏度与 cm/360 估算、结算命中率小结、失焦清键与回焦重锁**）；玩法全在 `games/fps/kernel.py`，由 `cordis.fps.yml` 配置树挂载（平衡参数集中在 yml） | `rayhold_a/b.png` |
| `frame_graph.py` | 交互 | **帧图驱动渲染（P3-b）**：渲染循环**按编译出来的计划**逐 pass 派发（`for name in plan.order`），离屏目标**按资源声明创建**（`'screen'`/`(1024,1024)`/`r32f` 都真的用到），每个 pass 绑哪张纹理来自 **`plan.reads_of(名字)`** —— 于是关掉一个效果时下游**自动**改读直通后的资源。按 `1`~`4` 现场开关四个效果（阴影/雾/景深/运动模糊）会**重编译**：HUD 直接显示 pass 数、被剔除的 pass 与别名组数的变化（关 0/1/2/3 个 ⇒ 8/7/6/5 pass）。四个效果的 GLSL 拼在同一个片段里（21 个 uniform） | `framegraph_01/02.png` |
| `motion_blur.py` | 交互 | **运动模糊**（④-4）：**相机重投影**——每像素从自己的深度反推世界坐标、再用**上一帧**的 view-projection 投回去，于是运动矢量天然带深度。三条只有带深度才成立的律（也是测试项）：**平移时 |mv| ∝ 1/z**（近处扫得远）· **纯旋转时与深度无关**（远处的山也糊）· **静止时恒为 0**（模糊自动消失，无需"静止检测"）。`1` 平移 / `2` 原地转 / `3` 推近 / `4` 静止 四种相机运动可直接对比；`` ` `` 快门 · `N` 采样 · `V` 看运动矢量图。数学在 `engine/motionblur.py` | `mblur_01/02.png` |
| `dof_focus.py` | 交互 | **景深 DoF**（④-3）：**弥散圆**（`CoC = A·f·Δz / (z·(z_f−f))`，带符号 —— 前景为负）+ **超焦距/景深范围**（`H = f²/(N·c)+f`）+ **散景盘**（黄金角螺旋，面积均匀 ⇒ 平均半径 2/3；`B` 切圆形/5/6/8 叶多边形）。场景刻意做成**沿视线排开**的一列：`[` `]` 扫对焦距离时，清晰的那一段在画面里扫过去；HUD 实时报各距离的 CoC（像素）。实测摄影事实：近侧 CoC 涨得快、远侧很快**饱和**（8m 对焦 f/2.8 时 1m 处 −85.6px、200m 处仅 +11.7px）。数学全在 `engine/dof.py` | `dof_01/02.png` |
| `volumetric_fog.py` | 交互 | **体积雾与光轴（god rays）**（④-2）：**高度雾的闭式积分**（按 `A` 在「闭式 / 逐步矩形」之间切换 —— 后者既出层状条纹、又会「改步数就让整幅雾变浓变淡」，两者并排可见）+ **Henyey-Greenstein 相函数**（`G` 调各向异性；前向散射才是光柱的成因）+ **单次散射**（每步查 CSM 的阴影图 ⇒ 柱缝里裂出光柱，实测画面中央走廊亮度 **88.3 vs 只雾 78.5 vs 无雾 77.1**）；四趟渲染（深度 → 阴影 → 场景 → 合成）；数学全在 `engine/volumetrics.py`（纯函数、可 headless 断言） | `fog_01/02.png` |
| `csm_shadow.py` | 交互 | **级联阴影（CSM）**（④-1）：把一张阴影图按视距切成 N 级（1~4，C 键切换），近处纹素细、远处也还在。数学全在 `engine/csm.py`（纯函数、可 headless 断言：PSSM 混合分割 / 视锥角点 / 紧贴光盒拟合 / **纹素吸附**消抖动 / 级选择）；地面是**程序化棋盘**（影子锯齿在棋盘上最刺眼），**V 键按级染色**一眼看出级联边界；左上是某级的深度图小窗（render-to-texture 自证） | `csm_01/02.png` |
| `boxward.py` | 交互 | **《归仓 / Boxward》**（P1-④ 方块解谜，机制致敬 Sokoban 1982）：**光栅贪心合批**（静态墙由 `greedy_mesh` 合并建网，补齐 `SdfVoxelCore.world_mesh` 留白）+ **正交等距视角**（偏航 45° + 俯角 45°，每个方块同时露出两个侧面 + 顶面 —— 原先轴对齐时只看到一个面、读起来像 2D；`Q/E` 切 90° 档、`P` 循环俯角 30/38/45/52°，WASD 随相机映射、屏幕上呈四个斜向）+ **BFS 求解器 auto-play**（headless 验收 / 录制 / 生成器验证同源）+ **程序化关卡**（反向拉箱打乱，可解性由构造保证）+ **关卡编辑器**（M 键摆格 / X 试解 / E 导出 JSON，三端同 schema）+ undo 与推数 par；玩法全在 `games/puzzle/kernel.py`，由 `cordis.puzzle.yml` 配置树挂载 | `boxward_a/b.png` |
| `brickward.py` | 交互 | **《砖境 / Brickward》**（BQM 机制致敬 B1~B3，机制致敬 BlockQuest Maker 2018 —— **不是移植、不是复刻**，只吸收玩法机制）：**机关解谜**（推箱 / 按钮 / 拉杆 / 门 / 金门+钥匙 / 尖刺 / 炸弹 / 火球 / 滚石 / 史莱姆，11 类元素，一格一步确定性模拟）+ **「连接」绑定**（开关→门，三种模式 open/toggle/close，落在 P0-5 自研的 `world3d.engine.orchestration.Bus` 上）+ **BFS 求解器 auto-play**（headless 验收 / 录制 / 生成器验证同源）+ 程序化种子关（由求解器把关可解）+ **谜题编辑器**（M 键：左键摆格 / `[` `]` 换道具 / **C 连接开关→门** / V 试解 / E 导出 JSON / I 载入 / B 新空白关，编辑器导出的 = 内核吃的 = `--flag level=` 读回的，三端同 schema）；等距视角与 boxward 同一套看的；玩法全在 `games/brickward/kernel.py`，由 `cordis.brickward.yml` 配置树挂载 | `brickward_a/b.png` |
| `swarmward.py` | 交互 | **《弹潮 / Swarmward》**（P1-⑤ 弹幕固定屏射击，机制致敬 Robotron 2084 1982）：**全向生存**（固定屏 24×15 正交）+ **双摇杆**（WASD 移动 + 方向键/鼠标射击）+ **程序化编波**（`wave_plan(seed, wave)` 难度单调 + `pathing.formation` 编队进场——pathing 核首个内核消费者）+ **particles 核首个内核消费者**（击杀碎屑/命中火花/受击冲击，`snapshot()` 渲染层淡出）+ 3 敌型状态机（直冲/游走射击/编队蜂群）+ 连击计分 + Aimlabs 手感件（受击白闪/量化结算）+ 10 波通关制与无尽 flag；玩法全在 `games/storm/kernel.py`，由 `cordis.storm.yml` 配置树挂载 | `swarmward_a/b.png` |

| `godhand.py` | 交互 | **《神之手 / GodHand》**（P1-①，机制致敬 Populous / From Dust）：鼠标「抬山 / 挖海」实时改写地形高度场，淹没或掩埋敌方聚落即胜；玩法在 `games/godhand/kernel.py`，由 `cordis.godhand.yml` 配置树挂载 | — |
| `tower_defense.py` | 交互 | **《戍卫之路 / Roadwarden》**（P1-② 首个游戏内核，机制致敬 Warcraft / Dune II 的「经济→兵力→战斗」循环）：24×24 格 + 固定车道 + 3 类塔（箭/炮/冰）+ 3 类敌人 + 5 波 + 胜负判定；玩法在 `games/tower_defense/kernel.py`，由 `cordis.td.yml` 挂载 | — |
| `skinned_creature.py` | 引擎 | **蒙皮骨骼动画（P2-3）**：加载**程序化生成**的带 skin 的 glTF「骨节蛇」（8 关节 / `assets/skinned_snake.gltf`），用蒙皮顶点着色器（`pbr_skin`）渲染并驱动骨骼链正弦摆动；A 切摆动 / SPACE 暂停 / R 复位；拖动旋转、滚轮缩放 | `skinned_01..03.png` |
| `gpu_cull_field.py` | 引擎 | **GPU 驱动渲染（P3-1，A/B/C 全做）**：4096 实例阵列，**剔除 + LOD + 命令生成全在 compute 里**（按 LOD 固定分区写可见表、命令的 instanceCount 由 atomicAdd 累加）；CPU 每帧只做 1 次 dispatch + 3 次 `glDrawArraysIndirect`；F2 切 GPU/CPU 剔除、F3 切 LOD、HUD 实时计数；含运行时能力探测 + CPU 回退 | `gpu_cull_01..03.png` |
| `wboit_demo.py` | 引擎 | **顺序无关透明（P2-2）**：Weighted Blended OIT（McGuire 2013）—— 4 个**互相相交**的半透明球，透明物一趟写 accum/reveal 两张 MRT 再合成，**无需排序**；S 切 WBOIT/排序、O 反转绘制顺序（可直观看出排序法会跳变） | `wboit_01..02.png` |
| `pointcloud_edl.py` | 引擎 | **点云 + EDL（P2-4）**：**程序化**点云（值噪声地形 / 双螺旋，20000~40000 点），`gl_PointSize` + 片元圆盘（imposter）；**EDL 全屏 pass** 按深度邻域差给轮廓加深（点云从"散点"变"有体积"）；E 开关 EDL、1/2 换云、`[`/`]` 调点大小 | `pointcloud_01..02.png` |
| `stillhall.py` | 交互 | **《静馆 / Stillhall》**（§14 **节点式漫游解谜**，致敬 Myst 1993）：固定机位 + **点击热点换景/取物/开机关**（非自由 WASD）+ 物品栏 + **谜题状态机**（顺序解锁链：取钥 → 点灯得齿轮 → 开终局门）；场景数据走 **JSON（与 scene_viewer / LLM 场景生成工作流同 schema）**且支持热重载（坏 JSON 拒收保旧）；`1` 键自动推进；**`--flag auto[,pace=0.9]` 循环重放**（录成片用 —— 默认跑完 5 步就静止） | `stillhall_01..02.png` |
| `voidward.py` | 交互 | **《星阑 / Voidward》**（§15 **Elite 式太空贸易**，四份 note 里范围最大）：1 星系（恒星 + 3 行星 + 1 空间站）+ 5 种货（价格 = 基准 × 供需正弦 + **种子驱动事件冲击**，确定性可复现）+ **惯性飞行**（松油门滑行）+ 海盗拦截战（击退有赏金）+ 舱位/炮 2 级升级；资产达标 10000 → won；WASD 推进、空格开火、B/V 买卖、N 升级、G 自动贸易 | `voidward_01..02.png` |
| `liminall.py` | 交互 | **《阈廊 / Liminall》**（§17 **后室循环走廊恐怖**，机制致敬 P.T. 2014）：**三幕混合**（L 形循环走廊 → noclip 坠入程序化后室迷宫 → 回走廊终局）+ **8 圈重装修**（事件表驱动：椅子/垂灯/涂鸦/红潮/走廊拉伸/假崩溃）+ **分阶段威胁**（纯氛围→实体远影→stalk 抓杀回圈） + **手电驱退**（L7/L8 照它它会退——自保核心手段）+ 3 谜题（灯语镜柜/涂鸦配电箱/终局电话三条件） + **非线性空间**（直线走回原点）+ 收音机杂音字幕 + 后室音床（荧光灯嗡鸣，逼近距离抬升）；内核 `games/` 外的 kkrieger 家族形态：`logic/liminall.py` + `presentation/liminall_{scene,app}.py` + `logic/liminall_audio.py`（全合成零素材） | `liminall_01..02.png` |
| `sandward.py` | 交互 | **《沙垒 / Sandward》**（§18 **UV 投影规则演示场**）：程序化重建的 dust 风格**块状竞技场**（中庭 + 四角场 + 环线，零外部素材）——**每一面墙/箱/地的 UV 由 `engine/texproj` 的世界投影规则生成**（面主导轴 + 五档贴图密度 3.0/4.0/4.5/5.0/5.5 米 = CS2 实测档 ÷32 等比缩放）；材质走 `proctex` 程序化 5 格图集（片元 `fract` 格内平铺 + 半像素内缩防渗色）；**PBR 三通道图集**（albedo / normal+高度 / mr=ORM；GGX 直接光 + 半球环境 + 法线贴图，切线由投影同源导出）+ **POM 视差**（12 步陡峭视差，P/[ ] 开关调深）；**Tab 四显示模式**（PBR / 棋盘格 / 密度色阶 / 通道视图-C 循环）；5 检查点巡游 + 碰撞分轴滑动 + auto 回放 | `sandward_01..06.png` |
| `pulsefall.py` | 交互 | **《落音 / Pulsefall》**（§16 **下落式音击**）：4 轨道（DFJK）+ 3 谱面（BPM 90/120/150，**种子复现**）+ 判定 3 档（PERFECT ±40ms / GOOD ±90ms / MISS）+ 血量与连击得分 + 结算（P/G/M + 准确率 + 最大连击）；音乐由 **audio 核按谱面程序化合成**（三层：低音/和弦/主旋律）；F4/F5 offset 校准、G 自动演奏 | `pulsefall_01..02.png` |
| `director.py` | 工具 | **可视化导演台（③）**：把关键帧系统（`engine/shot.py` + `engine/timeline.py`）和 `TimelineUI` 串成"**编排 → 预览 → 导出 → 录制**"闭环。三个编辑目标用 `T` 循环：`$camera`（position/target/fov）、`$env`（sun_intensity/sun_dir/ibl_intensity，**真·灯光演出**，渲染器每帧 apply）、场景节点（TRS，键盘微调）。`K` 记帧 / `DEL` 删帧 / `[ ]` 选通道 / `I` 换插值 / `M` 加幕 / `F2` 导出演出 JSON / `O` 载入 / `R` 重载场景；右侧**关键帧检察器**显示每通道的插值与键刻度（可点行选中、点键 seek）；内置默认演出「绕祭坛闭环环绕 + 主体自转 + 太阳随相机扫过」，`--shot-json <path>` 可回放导出的运镜 | `director_a..d.png` |
| `wardfall.py` | 交互 | **《城邦 / Wardfall》**（首个消费 `logic/town` 的 demo，后扩充为**诺德城邦**）：程序化中世纪城镇 —— Voronoi 街区**递归切分成联排**（`generate_town` 吐的是街区不是房子）+ da Vinci 式高度分布（教堂区高、贫民区矮）+ 城墙环重建（`wall['towers']` 去重 + 极角排序，平滑会打乱顶点序）+ **昼夜循环**（夜晚窗户按 per-face 哈希逐窗点亮、月光补光）+ 地平线无缝的天空渐变穹顶。诺德扩充（`_wardfall_nordic.py`）叠加：① **三级台地**（白漫城式：内城最高、外城最低，建筑/路/墙基都采样 `terrain_height` 依山而建）；② **船形屋顶长屋 + 中央火塘**（Jorrvaskr 倒扣战船屋顶，火塘 emissive + 点光）；③ **龙语墙**（glowing rune，L 键辉光开关）；④ **城堡 / 广场 / 城门楼**（Stone + 四角塔）；⑤ 城外**松林**；⑥ 绕城**飞龙**（龙 mesh 移植自 `nordic_saga`/`nordic_scene`，5 段独立 vertex_list + 各自模型矩阵，扑翼/淡入复用 `nordic_saga` 纯函数）；⑦ **飘雪**（CPU billboard，跟随相机 XZ）；⑧ **季节切换**（S 键深冬↔盛夏，录制中段自动过渡）；⑨ 程序化**多段情绪 OST**（复用 `fusion_audio` 情绪段：冬境 ambient → 巨龙 eerie → 城邦 band → 盛夏 ambient，失败回退 `nordic_audio.ensure_ost`）；并已接入**融合总集篇**（`FUSION_SEGMENTS` 追加 `wardfall_48s`=band / `wardfall_nordic_60s`=eerie 两段）。与 `nordic_saga.py` 关系：龙 mesh 直接复用其几何，位姿自定义为绕城圆形轨迹 | `wardfall_01/02/03_winter_dragon/04_summer.png` |
| `cellward.py` | 交互 | **《胞格 / Cellward》**（`logic/ca` 全部 141 条规则活演示）：4 类规则（life / 连续 / 多态 / 复合）自动轮播 + **5 档网格**（XS~XL，重型规则自动限制档位）+ 4 套色板渐变 + `GL_NEAREST` 纹理直灌（**8-bit 通道要过 LUT 归一化**，否则活细胞全黑）+ 固定步长累加器保证 `--shot` 可复现 | `cellward_01/02.png` |
| `lindenwood.py` | 交互 | **《林氏 / Lindenwood》**（首个消费 `logic/lsystem` 的 demo）：L-System 3D 植物 —— `Turtle3D` 线段**按端点重合还原父子树**，半径按 **da Vinci 定律** `r ∝ 叶片数^(1/2.4)` 反推 + 枝链扫变径管 + **风摆在顶点着色器**（位移 ∝ `pow(y/H, 1.6)`，根不动梢头摆）+ **四季**（只改叶色/落叶两个 uniform，落叶按 per-leaf 哈希整片掉）+ 5 物种（`1`~`5`） | `lindenwood_01/02.png` |
| `dungeonward.py` | 交互 | **《窟境 / Dungeonward》**（首个消费 `logic/dungeon` 的 demo）：三套生成器（随机房间+L 形走廊 / BSP 递归连通 / 元胞洞穴）实时切换，**墙只生成暴露面**（邻居是地板才出侧面，1536 格也不过几千三角）+ 房间按归属染色 + 自己再跑一遍**洪水填充**把「可达 / 总地板」两个数打到 HUD（不信任生成器的自述）+ 沿 BFS 最短路自动巡游的**火把光点**（暖光平方反比衰减）+ 轨道俯视 / **第一人称**（WASD + 拖拽转头，分轴碰撞贴墙滑行）双相机 | `dungeonward_01/02.png` |
| `cdlod_terrain.py` | 引擎 | **《远景 / CDLOD Terrain》**（首个消费 `engine/terrain_lod` 与 `engine/terrain_clipmap` 的 demo）：同一片 fBm 地形上两条 LOD 路线可切换 —— **CDLOD**（四叉树选层 + 单张模板 + 顶点 morph 消缝，**高度只存在一张 R32F 纹理里**，顶点着色器采样做位移与差分法线，每节点只改 4 个 uniform）vs **几何 clipmap**（嵌套 ring + 外层挖洞 + 中心按最细格距刚性吸附）。`L` 层染色 / `M` 关 morph（立刻看得见裂缝）/ `C` 换路线 / `R` 换种子 / 自动巡航；HUD 常驻 `coverage_report()` 的 cov min/max（正常 = 1/1，即单测里那条"无缝无重叠"断言）与 clipmap 的 rebuild/reuse 计数（刚性吸附省下的重建次数） | `cdlod_terrain_01/02.png` |
| `rigidward.py` | 交互 | **《刚境 / Rigidward》**（首个消费 `physics/jolt_lite` 的 demo）：刚体物理实验场 —— 方塔 / 球堆 / 台球开球 / 回弹对比 / 阶梯瀑布五场景 + 固定步长累加器 + `G` 换重力（地球/月球/木星）+ `I` 换迭代次数 + HUD 直读 `world.last_stats`（宽相候选 / 接触数 / 岛数 / sleep / 单步耗时） + **出界回收**兜底（`rescue` 计数，用来暴露 solver 的穿透边界） | `rigidward_01/02.png` |
| `collapseward.py` | 交互 | **《坍界 / Collapseward》**（`logic/wfc` 过程可视化）：用模块自己的 `_observe`/`_propagate` **逐步驱动求解**（`solve()` 只给终局），波函数压成 3D——候选越多柱子越矮越冷，传播把柱子"焐高烧红"，坍缩定格成路网地形 + **闪光零重建**（事件时刻写 `colors.a`、幅度写 `uvs.x`，片元里算余晖）+ 矛盾整局重启计数 + `check_adjacency` 终局校验 | `collapseward_01/02.png` |
| `crowdward.py` | 交互 | **《众径 / Crowdward》**（首个消费 `logic/behavior_tree` 与 `core/pathing_core` 的 demo）：AI 群体把「感知 → 行为树决策 → A* 求路 → 沿路移动 → 群体分离 → 循环」接成完整链路，每一步看得见 —— agent 颜色 = 当前行为分支（逃 / 休 / 采 / 送 / 逛），脚下折线 = A* 求出的路径；行为树每 agent 一棵（共享结构、各自 blackboard），优先级 Selector 自上而下（逃命压过搬砖），`Repeater` 把 flee 做成持续动作；A* 走引擎 `PathingService.find_path`（八向 + 对角 √2），`` `cordis.Context()` `` 即可建实例；求路由 `retarget` 的「目标格变了才重算」节流（逃命再加 2 格门槛），HUD 的 `astar` 计数即证据；`1-3` 场景 / `A` `Z` 增减群体 / `P` 路径线 / `R` 重置 / `W` 线框 | `crowdward_01/02.png` |
| `curveward.py` | 引擎 | **《曲径 / Curveward》**（首个消费 `logic/curves` 的 demo）：同一组控制点分别用 `catmull_rom_spline`（必过所有控制点、可闭合）与 `bezier_curve`（控制多边形只是牵引框）生成两条对照曲线；标记点沿曲线**以弧长匀速**行进（用 `curve_length` 做弧长参数化，避免曲率大处忽快忽慢），用 `catmull_rom_tangent_at` / `bezier_tangent` 取切线给朝向；`C` 切曲线类型 / `R` 换控制点 / `SPACE` 暂停；HUD 给曲线类型、采样点、总长、当前参数 t | `curveward_01/02.png` |
| `boidward.py` | 引擎 | **《群迹 / Boidward》**（首个消费 `logic/boids` 的 demo）：经典 boids 三力（分离 / 对齐 / 聚合）群集，每帧 `Flock.step(dt)` 推进，用**原生实例化渲染**一次画出整群（一只圆锥几何 + 逐实例位置/速度/颜色）；`P` 在 `PRESETS` 预设间循环、`A`/`Z` 增减群体、`D` 切捕食者、`C` 切「速度着色 ↔ 三力行为着色」、`SPACE` 暂停；HUD 给群体数 / 均速 / 当前预设 | `boidward_01/02.png` |
| `fsmward.py` | 引擎 | **《机枢 / FSMward》**（首个消费 `engine/fsm` 的 demo）：有限状态机驱动一群守卫 —— 每台实体一台 `Machine`（`idle`/`patrol`/`chase`/`attack`/`flee` 五态，挂 `on_enter`/`on_exit` 与距离/计时器驱动的 `transition`，颜色 = 当前状态），另用 `machine_from_keys` 时间轴驱动一台「导演机」演化 `calm→alert→panic` 改变危险半径；`R` 重置 / `1` 点选猎物 / `W` 线框；HUD 给相位、危险半径、**各状态分布**与最近一次切换 | `fsmward_01/02.png` |
| `box2dward.py` | 引擎 | **《箱境 / Box2Dward》**（首个消费 `physics/box2d_lite` 的 demo）：2D 刚体沙盒画成侧视 3D —— `World(gravity)` + 固定步长 `world.step(1/60)`，方块/圆从顶部掉落、堆叠、碰撞、滚动；到上限后把最上层已休眠的刚体回收到顶部续落（不删体，规避休眠悬空）；鼠标点地面制造爆裂冲量、`R` 重置 / `SPACE` 暂停 / `W` 线框 / `C` 接触点；HUD 读 `world._arbiters` 给刚体数 / 休眠数 / 接触对数 | `box2dward_01/02.png` |
| `replayward.py` | 引擎 | **《回响 / Replayward》**（首个消费 `logic/replay` 的 demo）：确定性录制 / 回放 / 自检 —— 一个固定种子 + 固定步长的粒子云先整段跑一遍，把每帧**状态**写进 `Replay.events`、每帧**输入**写进 `Replay.actions`；用 `verify_determinism` 证明仿真本身确定性，用 `Replay.from_dict(to_dict())` 的 JSON 往返证明回放精确复现（误差 0）；`T` 切 实时 / 回放 / 对照分屏、`R` 换种子重录、`SPACE` 暂停；HUD 给模式 / 帧号 / `DET=PASS` / 往返误差 / live-vs-replay 误差 | `replayward_01/02.png` |
| `terrainward.py` | 逻辑 | **《地纹 / Terrainward》**（首个消费 `logic/terrain` 的 demo）：纯逻辑层的高度场 + 烘焙着色——`height_at(wx, wz, seed)` 在 128² 网格上现算高度，`terrain_color` 按高度/坡度/光照给顶点上色（低地草绿 → 岩壁灰 → 雪顶白，蓝色为洼地水面）；与 `cdlod_terrain`（LOD 渲染路线）互补：这里展示的是**地形逻辑与着色层**。`R` 换种子 / `W` 线框 / `L` 切 SHADE/FLAT | `terrainward_01/02.png` |
| `particleward.py` | 引擎 | **《粒子境 / Particleward》**（首个消费 `engine/particles` 的 demo）：12000 颗粒子一次 draw，位置/大小/颜色 100% 在顶点着色器里由 `i_seed` + 累加相位 `u_time` 现推——CPU 每帧只写 5 个 uniform；`0` 星系漩涡（盘状 + 差速旋转 + 固定旋臂）`1` 喷泉烟花（抛物线 + 重力 + 寿命循环）`2` 湍流云（多频正弦位移）。**绘制层用裸 GL**：本机实测引擎 `ParticleSystem` 的 pyglet instanced/普通两条路径都会画出满屏巨大三角形（TF 捕获证明顶点阶段正常，问题在 domain/VAO 路径），docstring 里有完整排查记录——着色器源码与数据 API 仍 100% 来自引擎 | `particleward_01/02.png` |
| `eventward.py` | 逻辑 | **《事境 / Eventward》**（首个消费 `logic/events` 的 demo）：22 个彩球在圆形竞技场里弹跳，全部行为由 `EventBus`（`register_event_type` + `push_handlers` + `dispatch_event` 同步派发）驱动——撞墙 emit `on_bounce`（涟漪 + 日志）、发射器emit `on_spawn`（新球入场的淡入）、鼠标点击 emit `on_click`（全场合唱变色）；`C` 开关 Responder 订阅者，直观展示退订后某类事件不再被处理；HUD 给发射总数 / 分类计数 / 订阅者与 handler 绑定数，左侧滚动最近 10 条事件日志 | `eventward_01/02.png` |
| `ozzward.py` | 动画 | **《骨境 / Ozzward》**（首个消费 `anim/ozz_lite` 的 demo）：代码合成的 7 关节尾巴骨架 + 2.5 秒摆动 `Clip`，逐帧 `sample_clip` → `compute_skin_matrices` → 蒙皮 3360 顶点网格——关节沿链衰减摆动，网格平滑跟随（分段 HSL 着色让骨骼归属看得见）；`B` 叠加骨骼（关节球 + 骨连线）、`W` 线框、`SPACE` 暂停、`R` 重置时间；HUD 给 clip 名 / 当前时间 / 关节数 | `ozzward_01/02.png` |
| `contactward.py` | 动画 | **《锁境 / Contactward》**（首个消费 `anim/contact_ik` 的薄壳 demo）：接触约束双足 IK——左脚 RAW 支撑相绑骨盆局部坐标（世界滑移 ≈0.44m/步），右脚 LOCK 经 `contact_lock` 锚定到世界坐标（滑移 0）；`gait_targets` 生成交替支撑/摆动相与足部锚点，`two_bone_ik` 余弦定理解膝并做可达半径钳制，红色误差线直接画出踝→锚点的滑移；左右两具 14 关节人形同屏对照，HUD 给 RAW/LOCK 滑移、接触数与钳制次数；`--selfcheck` 13 条纯逻辑断言无窗口跑；**只参考了 FlowHMR/third_party 的问题定义，零第三方代码/权重** | `contactward_01/02.png` |
| `choreoward.py` | 引擎 | **《编境 / Choreoward》**（把根目录 `main.py` 的五幕演出拉进 examples 编制）：`logic/choreography` 官方宿主 `WorldApp` 的放映厅——48s 五幕无缝循环（升起 / 环形波 / 机械臂取放 / 螺旋 / 归位），机械臂三关节角度由两连杆**逆运动学**解出（余弦定理 + 方位角，`tests` 断言夹爪落点）、宝石由 `Skeleton` 夹爪世界矩阵按 `carry_weight` **真实携带**，相机走 17 帧电影运镜脚本；demo 本体只是 CLI 壳（`--smoke/--shot/--bench` + 模块级 `SHOTS`，bench 计时挂 `on_draw` 链），演出逻辑 100% 来自引擎 | `choreo_01..05.png` |
| `kkriegerward.py` | 引擎 | **《殿境 / KKriegerward》**（把根目录 `kkrieger_demo.py` 拉进 examples 编制）：`presentation/kkrieger_app.KKApp` 的放映厅——150s 六幕程序化漫游（走廊 / 大厅 / 核心 / 撤离 / 突入 / 圣殿），**零素材**：金属板/舱门/管道/无人机等几何即时生成、哈希抖动模拟"程序化纹理"、圣殿的 lathe 凹槽柱 / torus 嵌环 / (2,3) torus_knot 反应堆 / tube 导管是新几何类型；配乐纯 Python 离线渲染（约 2.2 万音符事件，首渲 ~25s 后走缓存 `assets/kkrieger_ost_150s.wav`，曲式与动画共用时间常量）；舱门开闭时刻按镜头过门时刻反推（关早了镜头穿门板）。同样只是 CLI 壳 | `kk_01..07.png` |
| `reactward.py` | 逻辑 | **《噬纹 / Reactward》**（creative coding 补位①：图灵斑图）：Gray-Scott 反应扩散——U+2V→3V / U→P 两行方程长出珊瑚/迷宫/蠕虫/泡沫/孤子全部斑图（F/k 是 Pearson 参数域实测点，5 预设自动轮播）；**GPU ping-pong** 用引擎 `engine.targets.RenderTarget`（RGBA16F，每帧 12 子步 fragment 3×3 拉普拉斯，边界 REPEAT 无限平铺）；初始场由初始化着色器现算（零素材），IQ cosine palette 调色，鼠标注入 V 可看斑图"绕开/吞掉"扰动 | `reactward_01/02.png` |
| `flowward.py` | 逻辑 | **《涡语 / Flowward》**（creative coding 补位②：无散度流）：curl-noise 流场——对标量流函数 ψ 取 2D curl 得速度场，**任何 ψ 都自动合法且无散度**（粒子永不堆积/抽空）；numpy 全程向量化值噪声 fBm（3 octave 非整数倍频破网格）+ 中心差分 + RK2，5000 粒子按速度 HSV 染色；拖拽注入衰减涡看它被流场撕开 | `flowward_01/02.png` |
| `audioward.py` | 引擎 | **《振响 / Audioward》**（creative coding 补位③：看得到的声音）：程序合成 24s 循环乐段（`engine.audio.Track`，A 小调 120BPM）→ **离线 FFT**（rfft 帧能量 → 64 对数频桶 + bass/mid/treble，双向指数平滑 + 95 分位归一化）→ 视觉只按 playhead 查表（**零运行时依赖**，无声卡也能跑）；64 柱对数频谱环（GL_LINES additive）+ bass 核心脉冲 + kick 冲击波环——**kick 时刻直接来自乐谱常量**（"编译期对齐"，非 onset 检测），画面与鼓点严格同帧、同 playhead 同画面（确定性） | `audioward_01/02.png` |
| `computeward.py` | 引擎 | **《洪流 / Computeward》**（GPU 计算调度轮，消费引擎新模块 `engine/compute.py`）：百万粒子（默认 2²⁰）全程 GPU——SSBO ×2（pos+life / vel+seed），compute shader 内完成力场→积分→重生（`hash(index,u_time)`），每帧 CPU 只做 dispatch+uniforms（**零回读**）；同一块 buffer 既是 SSBO 又是顶点属性源，compute→draw 之间一次 barrier（GPU 模拟 + GPU 绘制零拷贝的经典三步）；三预设自动轮播（星系旋臂 / 湍流云 curl-noise / 喷泉），速度模长染色 + 加色混合；`engine.compute.detect()` 试编译探测（真实窗口报 GL 3.3 但 430 可用——**别看版本号**），无 compute 环境自动降级 CPU 3 万粒子（同预设语义）；bench 888 fps（vsync 关，jank 0%） | `computeward_01..03.png` |
| `gltfward.py` | 引擎 | **《匣境 / Gltfward》**（AI 资产管线，消费 `engine/gltf` 真实 glTF 2.0 加载栈）：默认载入 Khronos Fox（`assets/gltfward_fox.glb`，CC0 / CC-BY 4.0 登记见文件头），`GLTF.load → build_scene_ex → make_skin_from_gltf → SkinnedMesh` 全链路，**驱动真实 glTF 动画**（3 clip：Survey/Walk/Run 各 21 通道，`Sampler.sample` → Node TRS → `update_world`）；数字键切 clip、R 重置、SPACE 暂停；**`--glb PATH` 灌任意外部 GLB**——TRELLIS.2 等 AI 生成资产（静态无 skin 自动回退 `Mesh`+`pbr`）直接进引擎渲染；相机按 AABB 自动取景 | `gltfward_01..04.png` |

| `brogueward.py` | 游戏 | **《渊境 / Brogueward》**（用引擎复刻 Brogue——"最接近原版 Rogue 的现代传统类 Rogue"）：3D 方块地牢爬行，**26 层完整闭环**（26 层取 Amulet of Yendor 回地表才胜利）；物品驱动成长（无经验等级：血药/力药/生命药 + 附魔卷轴=技能点）、走进即交互（走进取物/下楼/攻击）、对角禁穿墙角、FOV 记忆三态渲染（火把衰减可见 / 记忆暗紫 / 未知纯黑）、饥饿压制、怪物周期刷新（清不空一层）、3 种陷阱 + 毒气扩散（元胞扩散场）+ 火焰蔓延（点燃草地/烧穿门板）+ 水格减速、dragon/warden 远程、23 种物品 10 怪全程序化（音效 numpy 合成 16 种）。**后置清单五件套已补齐**：①门（1 宽咽喉点关门——挡视野、bump 开启、可烧毁）与机关宝藏室 vault（整间封门+守卫+稀有战利品+地板金染）；②魅惑药剂+魅惑盟友 AI（倒戈 40 回合、自动接敌、到期反水）；③武器攻击模式（矛 reach 隔位突刺 / 战斧 sweep 横扫全部正交邻敌）；④法杖（充能制、自动索敌：火焰点燃/闪电链跳/迟缓，命中才扣充能、耗尽碎裂）+ 戒指（被动：再生/潜行缩警觉半径/防护）；⑤录像回放（`--flag record` 记账成 JSON，`--flag replay=PATH` 按 DEMO_STEP 复演并**对账终局逐位一致**——演示 AI 用独立 `ai_rng` 流、游戏状态只由动作消耗 `rng`，复演才可能闭合）。机制参考 BrogueCE（AGPLv3）与官方 wiki，**未复制代码与数据表**（独立实现，数值重定）；消费 logic.dungeon / **logic.fov（本作新增反哺引擎，0.6.0 发版，视野/惊醒走引擎件+直线遮挡复检）** / pathing_core A* / engine.audio.SfxPlayer；渲染为自建 unlit 顶点色管线（引擎 Mesh 不走顶点色，FOV 每格变色需要）；`--flag seed=N` 固定种子、`--flag play` 关闭演示 AI | `brogueward_01/02/03.png` |
| `crystalward.py` | 48s | **《晶极 / Crystalward》**（晶体的极致色彩与形态，联网调研驱动）：全屏片元 SDF raymarch + **按波长积分的光谱渲染**（Wyman 对 CIE 1931 CMF 的分段高斯拟合 → XYZ→sRGB，不是调色板插值）——8 种晶习（立方 / 八面 / 菱形十二面体 / 六方柱+双锥头 / 板状燕尾双晶 / 针状放射晶簇 / **铋漏斗晶** / 扩散限制枝晶）× 8 类致色机理（Cr³⁺ 晶体场红宝石↔祖母绿 / Fe-Ti 电荷迁移 / F 心色心加热褪色 / **Bi₂O₃ 氧化膜薄膜干涉 `Δ=2nd·cosθ`** / **欧泊 Bragg–Snell 变彩** / 钻石 Cauchy 色散火彩 / 多色性双折射 / UV 光致发光）；Beer-Lambert 的光程 `L` 由**晶体内部二次步进**实测而非拍脑袋常数，色散让每个波长独立 `refract` 出射，底部可见光谱尺用同一套 CIE 转换把颜色模型自证出来；8 幕自动演出，`1~8` / `Q,E` 可任意组合"同形态不同机理"对照；**能力本体已反哺引擎仓** `siwpan/3dworld` 的 `world3d/engine/spectrum.py`（CPU 黄金参考）与 `spectral_glsl.py`（可注入 GLSL 片段），本演示按仓惯例保持自包含快照，四组核心 GLSL 函数与引擎逐字同式同常数（由引擎仓 `test_spectrum` 钉住）；不直接 import 是为了不让本仓 venv 的 PyPI 发行版与未发版模块分叉。调研来源、公式与许可记账见 `docs/crystalward_调研与致色机理.md` | `crystalward_01..05.png` |
| `posterward.py` | 24s | **《谪仙 / Posterward》**（复古未来主义动态海报，联网调研驱动，**引擎能力拼装**）：初版是自包含全屏片元 shader，v2 起改为直接消费 3dworld **0.7.4** 的三条引擎能力——① `engine/sdf2d_glsl`（胶囊 SDF / smin / 阿基米德螺线带 / 边缘带 / 分层着色 `shadeLayer`，与 CPU 版 `engine/sdf2d.py` 同式同常数，shader 不再手抄公式）；② **匣境通道** `engine.gltf.GLTF`（`scripts/make_posterward_glb.py` 程序化生成 `assets/posterward_ornaments.glb` 三件金饰：环 / 绸带背环 / 玉璧，`GLTF.load → build_scene_ex → Mesh` + `PRESETS['gold']` + `LightEnvironment` 墨色天穹 + 一盏暖点光，环绕仙女缓旋）；③ `engine.fonts.resolve_cjk_font` 真字题签（竖排「谪仙」，初版的抽象墨点已删）。海报本体：分层 2D SDF 拟人（俯冲、广袖飘裙、发髻飘发，smin 关节）+ 螺线带祥云（`|r − b·(θ+2πk)|` 最近圈）+ slat sun 日轮（近晕逐通道色散）+ 飘带 + 厚涂后处理（fbm 笔触角 / 鬃毛脊线 / 亮度分档）+ 版式（双线边框 / 朱印 / 暗角 / 颗粒）。光照三教训钉在 CPU/GLSL 双侧：①rim 用 `1−dot(n,L)` 会让整个背光面命中（要"朝光 × 近剪影"双条件）；②边缘带反转 smoothstep 会糊满内部（从内侧 `smoothstep(−0.055,−0.006,d)` 收紧）；③强逆光必须留底光项否则剪影全黑（沿 crystalward 的独立二次验证）。制作中还挖出并修掉引擎相机两处地雷（`OrbitCamera.position` 恒为基类默认 `(0,2,8)` → 已改属性委托 `eye`；`yaw=0` 的相机在 +X 轴不是 +Z）。bench median 57 fps @720p（含 5152 三角 PBR 层） | `posterward_01..03.png` |
| `texward.py` | 24s | **《织造 / Texward》**（贴图全链路，手册驱动）：`proctex` 管"生成"、`engine.texture`（0.7.5 新增）管"正确落地"——① **文件通道**（左球）：程序纹理先落盘 PNG 再经 `from_image_file` 走真实解码器，按 `role='base'` 以 **sRGB 内部格式**（GL_SRGB8_ALPHA8）上传，采样即硬件解码；② **内存通道**（中球）：`from_pixels` 上传，法线按线性格式 + `normalScale` 烘入（规范顺序：先缩放 XY 再归一化）；③ **ORM 单图三通道**（右球）：AO(R)+粗糙(G)+金属(B) 打一张图同时绑 `mr_tex` 与`occlusion_tex`（UE 省槽做法），通道值由 `unpack_packed` 逐像素核对并在 HUD 实时显示；另演示 **AO 分级**（漫反射全量、镜面 IBL `mix(1,ao,0.4)`——旧版 `(diffuse+spec)*ao` 会在缝隙里压出死黑）与账务 HUD（纹素密度 px/m、RGBA8/BC7 含 mip 显存、padding 推荐值）。1/2/3 选材质、N 法线、A AO 强度、D 调试通道 | `texward_01..03.png` |

> 上表 67 项与 `examples/*.py`（不含 `_harness.py` 兼容层）一一对应，也是
> `scripts/verify_demos.py` 逐项冒烟的对象；唯一不参与截图阶段的是
> `scene_viewer.py`——它由 `--file` 驱动、没有固定剧照时刻。

`scene_viewer.py` 用法定制（其余 demo 用上面的统一命令行）：

```bat
python examples\scene_viewer.py --file docs\llm_scene_demo.json
python examples\scene_viewer.py --file docs\llm_scene_demo.json --smoke 3
python examples\scene_viewer.py --flag orbit        # 相机自转（自演示 / 录成片）
```

### 演示专属开关（`--flag`，逗号可并列）

| flag | 作用 |
|------|------|
| `size3` / `size4`（particles） | 起始粒子尺寸倍率，用来单独看清径向软衰减 |
| `count4k`（particles） | 起始粒子数降到 4000（单颗才分得开） |
| `preset2`（particles） | 起始预设 = 喷泉（稀疏） |
| `pcf5` / `noshadow` / `noon`（shadow_map） | 起始 5×5 PCF / 关阴影 / 关自动环绕 |
| `all` / `seed2`（voxel_terrain） | 起始画全部面（对照剔除）/ 起始换一个种子 |
| `reseed` / `reseed-sync`（terrain_flyover） | 1 秒后触发一次**渐进**重建 / **同步**重建（A/B 对照用） |
| `nostatics`（engine_showcase） | 关掉静态柱林（看视锥剔除的差异） |
| `walk` / `interact` / `hotreload`（scene_walker） | 起始进入漫游 / 无人值守自检互动 / 自检热重载（临时副本） |
| `timed` / `victory`（scene_walker） | 自检：短时限挑战 / 自动三连唤醒（验证结算卡与音乐叙事） |
| `digdemo` / `topdown`（blockworld） | 自检：自动挖→放闭环（验证 DDA + 区块重建）/ 高空俯瞰诊断视角 |
| `go`（kid_a_walker_3d） | 自检/录制：自动探索（航点导航 + 走廊居中 + 自动收集） |
| `auto` / `seedN`（rayhold） | 自动驾驶（BFS 奔出口 + 遇敌自动射击，与 headless 验收同款）/ 开局换种子（如 `seed1234`） |
| `auto` / `seedN` / `level=路径`（boxward） | 求解器回放连续闯关（与 headless 验收同款）/ 按种子加载生成关 / 加载 JSON 关卡 |
| `auto` / `endless` / `seedN`（swarmward） | 闪避 AI 自动打满 10 波（与 headless 验收同款）/ 无尽模式（不清波判定）/ 按种子开局 |
| `cascades=N`（csm_shadow） | 起始 N 级级联（按级别染色看级联边界） |
| `thick`（volumetric_fog） | 起手就是浓雾（默认较淡） |
| `rack`（dof_focus） | 起手自动扫焦（对焦 3m ⇄ 90m）——**录成片要用它**，默认模式要手动拖对焦 |
| `stop`（motion_blur） | 静止相机（对照：验证"相机不动就没有模糊"）——**别用于录成片** |
| `auto` / `pace=N`（stillhall） | 循环重放点击序列（自演示/录成片；默认跑完 5 步就静止）/ `pace=` 改每次点击间隔（默认 0.45s） |
| `orbit`（scene_viewer） | 相机自转 8°/s（自演示/录成片；不开则相机只跟鼠标走 ⇒ 录出来是一张静止的图） |
| `autumn` / `still`（lindenwood） | 起手就是深秋（橙红叶色，落叶片可见）/ 关掉风（对照"风在顶点着色器里"） |
| `hold`（collapseward） | 关掉"解完 5 秒自动换 seed 再来一局"（定格观察终局用） |
| 物种名（lindenwood） | `--flag oak|shrub|willow|elm|sapling|bush` 指定起手物种 |
| `hold` / `low` / `shape=N` / `mech=N`（crystalward） | 关自动演出手动把玩 / 光谱采样 14→8（掉帧时）/ 起手指定形态 / 起手指定致色机理，逗号可并列 |
| `hold` / `nograin` / `noimpasto` / `no3d` / `notext`（posterward） | 定格观察造型（对图迭代用）/ 关胶片颗粒 / 关厚涂笔触 / 关 3D 金饰层 / 关真字题签（对照），逗号可并列 |

常用按键（各 demo 底部有完整帮助行）：`SPACE` 暂停、`ESC` 退出是统一的；
**方块世界** `N`/`P` 切幕、`←`/`→` 快退快进 5s、`C` 切电影/自由相机、`R` 重播；
此外 **粒子** `[`/`]` 调尺寸、`,`/`.` 调数量；**体素** `R` 换种子（渐进重建）、
`H` 切剔除对照（首次会懒建"全部面"网格）、`F` 线框；**阴影** `P` 切 PCF、
`B` 切 bias、`S` 开关阴影；**太阳系** `1..8` 聚焦行星（自动取相位视角）、
`V` 相位锁定、`0` 全景；**地形** `R` 换种子（渐进重建）；
**山** `N` 人格测验（答案嵌进生成参数）、`R` 随机新山、`C` 召唤流星、
`M` 静音、`A S D F G H J K` 弹钢琴。

## 渐进重建（换种子不冻画面）

地形与体素都支持"换一个世界"，早期版本是同步重建，画面会明显卡一下：

| | 同步重建（对照） | 渐进重建（现状） |
|---|---|---|
| `terrain_flyover` `R` | 最慢帧 **1132 ms** | 最慢帧 **62 ms** |
| `voxel_terrain` `R` | 最慢帧 **352 ms** | 最慢帧 **23 ms** |

做法：把生成拆成"按行/按列"的小块，每帧只啃固定的毫秒预算（terrain 8ms /
voxel 6ms），旧网格一直画到最后一次性替换。复现对照数据：

```bat
python examples\terrain_flyover.py --bench 5 --flag reseed        :: 渐进
python examples\terrain_flyover.py --bench 5 --flag reseed-sync   :: 对照（同步）
python examples\voxel_terrain.py   --bench 5 --flag reseed        :: 渐进
```

剩下的几十毫秒是**换网格时的显存上传**（一次性），无法再摊——除非改成
流式更新顶点缓冲。体素那 352→23 里另一半功劳来自把"全部面"对照网格
改成按 `H` 懒建（11MB 顶点数据，之前每次重建都白传一遍）。

## 真实帧率（1280×720，vsync 关闭，`--bench 3`）

| demo | 均值 fps | p1 fps | 最慢帧 ms | 备注 |
|------|---------:|-------:|----------:|------|
| demoscene_tunnel | 1214 | 669 | 2.4 | 纯片元，最轻 |
| particles_gpu | 750 | 463 | 3.3 | 4.5 万实例，CPU 零写入 |
| raymarch_sdf | 725 | 514 | 255¹ | 每像素最多 96 步 |
| water_waves | 691 | 404 | 3.4 | 8 万三角 + 顶点位移 |
| solar_system | 686 | 443 | 3.3 | 层级 + 实例化小行星带 |
| voxel_terrain | 675 | 441 | 3.1 | 面剔除 + 懒建对照网格 |
| shadow_map | 660 | 391 | 3.8 | 两趟渲染 + 1024² 深度图 |
| terrain_flyover | 596 | 396 | 4.0 | 7.3 万三角地形 |
| boids | 125 | 105 | 17.5 | **CPU 端群集 step ≈9.5ms/帧**，唯一的 CPU 瓶颈 |
| minecraft_style | 456 | 337 | 315¹ | 2 万面地形 + 1188 水面 + 实例化云/方块 + 3 只生物 |
| crystalward | 1142 | 594 | 2.0 | 首幕立方萤石（14 点光谱积分 + 晶体内部二次步进）；最重的**铋漏斗晶 + 氧化膜干涉**场景 `--bench 3 --flag hold,shape=6,mech=3` 为 766 / p1 491 / 最慢 2.6ms |

¹ raymarch 与 minecraft_style 的最慢帧都是**一次性开销**（着色器编译 / 首帧上传
顶点与实例缓冲），2050 帧里各 1 帧、jank 占比 0.0%，预热后进入稳态。

> 这张表就是为什么要做 `--bench`：在 vsync 开着的默认窗口里，上面每个数字
> 都会显示成 "59.9 fps"，看不出任何差别。

`logic/boids.py`、`logic/waves.py` 是其中两个 demo 的**逻辑层模块**：
不 import `pyglet.gl`，可无窗口导入与单测（`python -m tests.run_tests`）。

## 参考样板

新写 demo 请先看 `demoscene_tunnel.py`——它是最短的完整例子，
演示了 `DemoApp` 的全部覆盖点（`setup/update/render/on_key` 与 `SHOTS` 声明）。

## 踩过的坑（写在这里省得每篇重踩）

- **几何 API**：pyglet 2.1.16 已移除 `Batch.add` / `c3f`，一律用
  `program.vertex_list(...)`；着色器里用到的属性必须都声明，否则
  未使用的属性会被 GLSL 优化掉、pyglet 报 `ShaderException`。
- **实例化**：2.1.16 原生支持 `ShaderProgram.vertex_list_instanced(...)` +
  `add_instance(...)`（域初始 `_instances=1`），**不要**手搓 VAO/VBO；
  实例属性若不给初始数据会被**静默丢弃**（源码里是 `except KeyError: continue`），
  随后赋值报 `not an instanced attribute`。每帧只更新少量实例属性可以，
  几万条逐帧更新会掉帧。
- **帧率**：`pyglet.app.run()` 默认 `interval=1/60` 给窗口重绘**排程**，
  所以"关掉 vsync"也不会更快——要量真实吞吐必须 `run(interval=0)`（`--bench` 已处理）。
- **加性混合的饱和**：粒子用 `GL_SRC_ALPHA, GL_ONE` 叠加时，密度一高必然糊成
  色块、单颗的软衰减无从谈起；`(1-d²)²` 这种"平顶"剖面更是雪上加霜。
  现在的做法是高斯剖面 + 面积缩放时按 1/k² 补 alpha + 提供数量档位（`,`/`.`）。
- **`Framebuffer.clear()` 在 2.1.16 是坏的**：它把附件点枚举
  （`GL_COLOR_ATTACHMENT0|GL_DEPTH_ATTACHMENT`）当成 `glClear` 的掩码传下去，
  驱动报 `GL_INVALID_VALUE`；要自己 `glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT)`。
- **多纹理绑定**：pyglet 2.x 的 `Texture.bind()` **默认参数是 unit 0**，且内部
  自己 `glActiveTexture`——外面先 `glActiveTexture(GL_TEXTURE1)` 再无参 `bind()`
  会被**拽回 unit 0**，多张纹理叠在一起（后绑覆盖前绑，其余单元空 → 采样黑）。
  正确用法：**把单元号直接交给 `bind(0/1/2)`**。（§19 执行中 PBR 全黑根因，
  用临时 `u_dbg` 逐分量可视化定位：albedo 正常 / 其余全黑 → 一眼锁定采样层。）
- **顶点属性静默丢弃**：`ShaderProgram.vertex_list` 对**着色器里不存在**的属性名
  是 `continue` 跳过（只在 `debug_gl_shaders` 下打警告）——拼错名字不会报错，
  只会拿到 GL 默认值（全零），表现为"光照全黑"。属性名必须与 GLSL `in` 声明
  逐字一致（项目既有 shader 用 `normals`/`uvs`，新写 shader 起名时注意对齐）。
- **EngineApp 的 SHOTS 快照**：`EngineApp.__init__` 会把 `SHOTS` 快照成
  `self._shots`（排序后）——子类在 `setup()` 里改类属性/实例 SHOTS **都不生效**，
  要覆盖 `self._shots` 本身（演示专属截图用）。
- **DPI**：`pyglet.options['dpi_scaling'] = 'real'` 必须在建窗口前设置，
  `platform/app.py` 已经统一处理；截图走 `glReadPixels` 按实际 buffer 尺寸读，
  不用 `get_color_buffer()`（后者会按被 DPI 放大的 VIEWPORT 读，出黑边）。
- **旋转**：用 `world3d.logic.animation.quat_to_mat4`，pyglet 自带
  `Quaternion.to_mat4()` 实测是转置的。
- **顶点色要 4 元组**：着色器属性是 `vec4`，返回 3 元组会让顶点缓冲少 1/4 的
  float，报 `Invalid data size for 'colors'`（地形渐进重建时踩过）。
- **路径**：不许写死盘符，一律用 `platform.app.PROJECT_ROOT` / `DOCS_DIR`；
  控制台输出一律 ASCII（中文在 GBK 代码页的 cmd 里会变乱码）。
- **索引网格要展开**（lindenwood）：`engine.geometry.tube` 返回**带索引**的
  网格（顶点去重），直接拿 `positions` 当三角汤喂 `vertex_list` 会按
  "每 3 个顶点一个三角形"重新配对，画出来一团乱麻 —— 必须按 `indices`
  展开成无索引顶点流。
- **uniform 被优化掉**（lindenwood）：片元着色器声明了 uniform 但**没用**，
  GLSL 编译器会把它优化掉，之后 `prog['u_xxx'] = ...` 直接抛
  `ShaderException: A Uniform with the name ... was not found` —— 声明的
  每个 uniform 都要真用上。
- **8-bit 纹理要过 LUT**（cellward）：把格值直接写进 `GL_R8` 纹理，采样时
  GL 会归一化（1/255≈0.004），活细胞全黑、只剩拖尾在发光 —— 先用一张
  256 项查找表把值乘到 0..255 再写 `bytes`。
- **`town.generate_town` 的三个形状事实**（wardfall）：① `wards[].buildings`
  是**街区（lot）**不是房子（宽度 p50≈4、p90≈26、max≈48 城镇单位），要自己
  递归切分；② 缩放要按 `wall['radius']` 而不是包围盒 —— 包围盒含外郊、会
  膨胀 4~8 倍把城缩成一个点；③ `wall['shape'].verts` 经平滑后**顶点序被打乱**
  且有重复点，城墙环要按 `wall['towers']` 去重 + 极角排序重建。
- **L-System 的 `F→FF` 是指数膨胀**（lindenwood）：`iters=6` 时公理里的一个
  `F` 会变成 64 段直管 —— 文法里枝条长度由"剩余展开次数"决定，调文法前先
  算清楚每层 `F` 的实际段数；树干分叉在原点的文法（如橡树）要补一段合成
  主干，否则是"三脚架"。
- **WFC 方向键错位（引擎已修）**：`logic/wfc._DIRS` 曾把右/左/上三个方向的
  相容键写错位 —— 对称边瓦片（单色边）完全测不出来，道路这类不对称瓦片集
  则步步矛盾、50 次重启全败。回归测试 `tests/test_wfc.py::
  test_solve_asymmetric_edges` 已钉死。
- **per-fragment discard 要 per-leaf 恒定随机数**（lindenwood）：用插值 uv
  哈希出的随机数在一片叶子内**逐顶点不同**，`discard` 会把叶片啃成锯齿
  碎块 —— 把每叶随机数写进 `colors.a`（没开混合，alpha 通道免费）随顶点
  传下去才是整片掉。collapseward 的"事件闪光"也是同一招（a=事件时刻、
  uv.x=幅度），网格只在状态变化时重建。

### 2026-10-26 ~ 10-27 这轮新踩的坑（dungeonward / rigidward / cdlod_terrain / crowdward）

- **`verify_demos.py` 必须注入 `WORLD3D_PROJECT_ROOT` / `WORLD3D_CONFIGS`**
  （2026-10-26 修）：批量验收启动子进程时原本没设这两个变量，13 个依赖 cordis
  配置树的 demo 集体 FAIL（手工跑因执行过 `env.bat` 而全过）。另外要跳过下划线
  开头的内部模块（`_wardfall_nordic` 被当成演示跑必然 FAIL，是噪声不是缺陷）。
- **`3dworld` 的版本上限曾把引擎锁死在 0.3.0**：`requirements.txt` 写
  `>=0.3.0,<0.4` 时 pip 只能拿到 0.3.x，而 0.3.x 的 wheel **没有**
  `world3d/physics`、`anim`、`engine/terrain_lod`、`engine/terrain_clipmap`，
  于是依赖这些模块的 demo 全表现为"引擎没发布这个能力"。实测 **PyPI 的 0.4.1
  wheel 全部带齐**，2026-10-26 已抬到 `>=0.4.1,<0.5`。
  ⇒ 看到"引擎没这个模块"时，**先怀疑自己的版本上限，别急着怪上游**。
- **`numpy` 不在 `3dworld` 的 `install_requires` 里**（0.4.1 的 Requires-Dist
  只有 pyglet/PyYAML/watchdog），但 `physics`/`anim`/`engine/terrain_lod` 都
  `import numpy` —— 干净 venv 装完引擎直接 import 就炸。演示仓 `requirements.txt`
  已显式列出 numpy（引擎下次发版应把它收进去）。
- **`world3d.logic.noise_vec` 还没发布**：它在引擎仓里是未跟踪（`??`）的新文件，
  wheel 0.4.1 里没有。demo 别依赖它 —— `cdlod_terrain` 第一版就撞了（本地源码树
  环境全过，换真实 wheel 直接 `ModuleNotFoundError`）。改用 `logic/noise.heightmap`。
- **venv 里装的可能不是 PyPI 版（最阴的一条）**：`pip install` 源码树装出来的
  版本号也是 0.4.1；之后再 `pip install 3dworld==0.4.1` 会因版本号已满足而
  **直接跳过**，venv 里留的还是源码树那份（可能旧于 wheel）。本地验证"看起来全过"、
  用户 pip 装的环境却炸。⇒ 模拟用户环境必须 `pip install --force-reinstall
  --no-deps 3dworld==<ver>`，换环境后重跑一遍全量验收。判据看文件行数/函数是否
  存在，别看 `pip show` 的版本号。
- **覆盖 `DemoApp.close()` 必须 `super().close()`**（wardfall 踩过）：基类
  `close()` 才是 `self.window.close()`；wardfall 为了关音频覆盖了 `close()` 却只关
  音频不关窗口 ⇒ `pyglet.app.run()` 永不返回 ⇒ `--smoke` 跑完逻辑后进程不退、批量
  验收一路等到超时（rc=-9）。交互式点 ✕ 看不出来，只有程序化关闭才暴露。
  对照 `nordic_saga.py` 的同款 `close()` 带了 `super().close()`。
- **`behavior_tree.Cooldown` 只有 `ticks`（帧计数）没有 `seconds`**：传 `seconds=`
  直接 `TypeError`；而且**绝不要把它套在 Selector 里较低优先级的 Sequence 上**——
  cooldown 期间整支返回 FAILURE，会被更低优先级分支（如 wander）劫持，agent 在
  "去干活"和"乱逛"间每 N 帧抽搐。节流改由业务层（如 `retarget` 的"目标格变了才重算"）
  承担更稳。`Repeater(name, child, times=1)` 的 `times=1` 语义是"每帧都 tick 子节点、
  且恒报 SUCCESS"（不是只跑一次），想做持续动作传 `times=1` 即可。
- **基类 `DemoApp._on_key_press` 已拦截 ESC（关窗）/ SPACE（暂停）**：子类覆盖
  `on_key` 时**不必**调 `super()`，ESC/SPACE 仍生效；只有 HELP 文案要和实际接的键一致。
- **jolt_lite 运行时能力边界（rigidward 实测）**：窄相只用解析流形，可靠组合仅
  球-球 / 球-盒 / 轴对齐盒-盒；旋转盒、胶囊、宽扁砖长塔（≥6 层）、骑缝多支撑
  （金字塔）**全都会穿透**；崩法很隐蔽——缓慢下沉→中心越过地面顶面→接触法线翻向→
  继续下推沉到 -80~-145m；**±6mm 初始错位就能让整齐方塔 0.33s 塌穿**。判死活看
  `min_y` 即可。runtime 选场景时绕开这些构型。
- **pyglet 2.1 的 `window.caption` / `window.vsync` 是只读 property**（choreoward /
  kkriegerward 实测）：赋值直接 `AttributeError`，要走 `set_caption(...)` /
  `set_vsync(...)` 方法。宿主是引擎自管窗口的 App（`WorldApp`/`KKApp`，窗口在
  renderer 里建）时，改标题 / 关 vsync（`--bench`）都只能在拿到 window 后调
  setter 方法，不能像 `DemoApp` 那样在建窗参数里指定。
- **薄放映厅 demo 的 `--bench` 计时**：引擎宿主 App 没有 harness 的
  `_sample_frame_time`，基准计时可以往 window 的 `on_draw` 链上再 push 一个
  handler（返回 `None` 不阻断既有绘制），量 on_draw 链间隔并丢弃前 1.0s 预热
  （`pyglet.app.run(interval=0)` + `set_vsync(False)`，输出格式对齐
  `verify_demos.py` 的 `BENCH_RE` 即可进批量基准）。
- **DynamicBatch 忘 begin() = 历史残影**（brogueward 实测）：每帧 CPU
  重建的批次，`count` 与 `_pos` 若不每帧清零，旧帧实体会滞留数组被
  一并上传——画面上出现"实体走过的轨迹"。`begin()` 必须在每帧 add
  之前调用；pyglet attribute 赋值要求**等长**，所以批次容量恒等于
  count、实体数变化才重建 vertex_list。
- **FOV 的 opaque 回调语义传反了会"看起来还行"**（brogueward 实测，
  MVP 轮埋雷、门系统才炸出来）：`logic.fov.compute_fov(opaque, ...)`
  的约定是 **True = 挡光**。一直传 `lv.transparent`（True=透明）时
  地板挡光、墙透光——视野缩成贴身 9 格，三态渲染依然"正常"，没人
  肉眼对比过就发现不了。直到给门做"关门挡视线"复检才现形。教训：
  回调语义类 API 接线时，先跑一个直线走廊断言（墙后不可见）。
- **slope 窗口 shadowcasting 会从墙角斜缝"绕射"**（brogueward 实测）：
  T 字口正后方 1 格（关门后）会被斜向 beam 标亮——这是此类算法的
  固有保守泄漏，引擎版与内置 fallback 都有。解法：FOV 后置
  `visible_through`（Bresenham 逐格复检）剔除；墙/门格自身是射线
  端点仍保留（看得见墙、看不见墙后）。
- **回放确定性要求 AI 与游戏分 RNG 流**（brogueward 实测）：演示 AI
  直接消耗 `game.rng` 时，复演端不重跑 AI → rng 流错位、终局必然
  分叉。给 AI 单开 `ai_rng`（独立种子派生），游戏状态只由**录下的
  动作**消耗 `rng`，录像复演才能逐位闭合（含 result 对账）。
- **引擎 Mesh 管线没有顶点色**：`MeshData.colors` 存在但 `Mesh._upload`
  不上传（颜色在 Material uniform）——需要"每格变色"的场合（FOV 光照、
  棋盘地形）要么自建 program.vertex_list 顶点色管线（brogueward 做法），
  要么等引擎 Mesh 支持 colors 透传。
- **pyglet 2.1 缓冲 API 三则**（reactward / flowward / audioward 实测）：
  ① `Texture` 没有 `.use(unit)`（3.0 才有）——绑纹理单元要手写
  `glActiveTexture(GL_TEXTURE0+u); glBindTexture(...)`；
  ② `vertex_list` 的 attribute（如 `vl.position`）**读回是 list 不是 ndarray**，
  别在它上面调 numpy 方法，自建数组再 `[:] = arr.ravel()` 赋回去；
  ③ 创建与赋值都只收**扁平 1D** 数组——2D ndarray 直接传会被 `len()` 当成
  顶点数（`(24,3)` 报 "Expected 72, got 24"），一律先 `.ravel()`。
- **手工跑 demo 记得先设 `WORLD3D_PROJECT_ROOT`**（否则 `--shot` 的相对剧照
  路径会落到 site-packages/docs/ 下——verify 的 `child_env()` 会设，手工跑
  忘了就"明明跑成功图却不见了"）。`assets/` 相对路径同理（kkrieger OST 缓存）。
- **glTF 动画的四元数序（gltfward 实测）**：`engine/gltf.py` 的
  `animations()` 走 `_as_value`，rotation 采样值**已经是引擎 wxyz 序**（载入
  时从 glTF 的 xyzw 转过一次）——消费端别再转（二次转换会静默旋错方向）；
  静态 bind pose（`node_trs()`）同样返回 wxyz。
- **同块 buffer 的 SSBO↔顶点属性复用（computeward 实测）**：glGenBuffers 建
  的 buffer 目标无关——compute 里 `glBindBufferBase(GL_SHADER_STORAGE_BUFFER)`
  写、draw 里 `glVertexAttribPointer` 读，中间一次 `glMemoryBarrier`
  （`engine.compute.barrier()`）即可，百万级模拟零回读。能力探测必须**试编译**
  （`engine.compute.detect()`）：本机真实窗口上下文报 GL 3.3（shadow context
  才报 4.6），驱动放宽 430 可用但规范不保证——看版本号会误判。
- **verify_demos.py 硬编码 `.venv`**：依赖「未发版引擎模块」的 demo 在旧
  wheel 环境会 import 失败——computeward 的做法是把新模块 import 包
  try/except **自动降级 CPU 路径**（verify 走降级路径通过，GPU 主路径用
  源码树 venv 单独验证）；引擎发版后 wheel 里的模块自动接管。

### 2026-11-14 crystalward：光谱渲染这轮新踩的坑

- **"物理正确的点光"会让整颗晶体黑成剪影**：第一版 `envLum()` 只用两颗
  `pow(dot, 190/260)` 的极小高亮点（照搬"火彩要小而亮的光源"这条宝石学结论），
  结果折射出射方向**几乎不可能命中**任何亮点，透射项 ≈ 0.045，再经 ACES
  色调映射压一层 → 剧照里只剩一圈黑轮廓 + 微弱紫边。修正不是"调大增益"，
  而是把环境补成**三层**：基础照度 0.42 + 宽瓣 `pow(...,7/22)` 负责亮度与
  色散可读性 + 极窄点光负责火彩闪光；同时给晶面加 `diff`（否则立方体读成
  平的黑纸片）、给 Fresnel 反射加 0.30 基底（否则薄膜干涉/变彩根本铺不满面）。
  ⇒ **结论：折射类材质的照明不能只靠方向采样，必须有与方向无关的底光项。**
- **反向的坑：无色镜面反射会把体色洗成粉彩**：第二版把 Fresnel 反射统一抬到
  0.30 基底，反射项是所有波长等量叠加 ⇒ **天然就是白光**，占掉约 1/3 亮度后
  紫萤石变淡紫、祖母绿变灰白、钻石火彩全白。解法是把反射基底按机理分流：
  只有"假色"类（薄膜干涉 / 变彩 / 荧光）才需要高反射基底（颜色来自表面），
  体色类只留纯 Fresnel（≈0.045）；再降总增益、把 `a(λ)·L` 的系数从 1.55
  抬到 2.70，浓度才回来。⇒ **光谱渲染里"白"不是亮度，是噪声源。**
- **高阶干涉色必然偏粉彩**：`Δ=2nd·cosθ` 到 ~2000nm 时，400~700nm 内跨 2~3
  个干涉级，多峰叠加趋近白。要"极致色彩"得把氧化膜压回**一级干涉**区间
  （演示取 300nm 左右），这也正是薄膜厚度与可见光波长同量级时最鲜艳的实测结论。
- **钻石火彩要"暗底 + 彩色闪光"**：无色基质若和彩色宝石一样给高基础照度，
  结果就是一块白。把基础项 0.62→0.34、方向响应 1.45→2.20，逐波长 `refract`
  打在窄点光上的差异才读得出来。**还有更隐蔽的一层**：n=2.417 / 临界角 24.4°
  使大半像素落进 TIR 分支，而该分支的 `envT` 与波长无关 ⇒ 照样全白。
  必须给"内反射回程"也按 `n(λ)−n_D` 做切向偏折（演示放大 7 倍），再用
  **单道随空间扫动的窄缝**每像素只放行 1~2 个波长（固定多道缝 / 宽缝会让
  太多波长同时通过，积分又回到白），并且**连 Fresnel 反射项也随缝走**——
  否则 n=2.417 下斜面 fres≈1 的白反射会直接盖住火彩。这个放大是观感补偿，
  已在调研文档的待复核项里注明；单频扫动会画出等距光栅条纹，改用双频叠加
  才让色斑弯曲自然。
- **逐波长 `refract` 的色散要靠宽瓣才看得见**：n(λ) 差异带来的出射方向偏移
  只有几度，若环境只有极窄峰值，所有波长的响应都是 0，火彩等于没实现；
  加 `pow(...,22)` 的中等宽度光瓣后，不同波长才落到响应曲线的不同位置。
- **双折射相位差必须挂在实际光程上**：初版用 `cosθ_t` 当光程，相位恒定
  ≈0.1rad，干涉色完全看不出来；改成 `Δφ = 2π·Δn·L/λ`（L 来自内部步进）
  后，厚薄不同的部位才出现色序差。
- **六方晶头不能用 `max(prism, cone)`**：求交只会把柱体削矮，长不出尖；
  正确是柱体与双锥取**并集** `min(prism, cone)`，并给锥加 `r − R` 约束，
  否则会在柱外长出薄片。
- **HUD 状态行过长会把标题挤掉**：`Hud.set_status()` 在标题+状态超宽时
  自动隐藏标题。光谱渲染想报的参数很多（nD/B/膜厚/采样数），必须压缩到
  ~65 字符，否则 4 张剧照里 2 张没有标题。
- **底部光谱尺别压在 HUD 底条上**：`by=0.058` 时和帮助行（y=16px）叠在一起；
  抬到 `by=0.105`（约 76px）才完全避开 30px 底条。
