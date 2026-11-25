# Riftward 实验索引（2026-11-25）

> 这轮从“暗黑式地图/装备”转向“能力验证台”。功能没有消失，只是拆成独立 spike；
> 每个 spike 都有独立入口和截图，避免一个 demo 塞不下所有验证目标。

## 当前主验证

| 入口 | 验证什么 | 截图 | 状态 |
|---|---|---|---|
| `python experiments/monster_civil_war.py --ffa --shot` | **30 只独立实例 + 高度场地形**自由混战；最近敌人索敌、贴地、攻击、击杀 +1SP | `docs/monster_ffa.png` | 主路径，本机约 21–23fps |
| `python experiments/monster_civil_war.py --boss --shot` | Boss 1v6；160HP/AC17/+9/单攻 | `docs/monster_boss_vs_six.png` | 平衡台 |
| `python experiments/civil_war_sim.py --matches 200` | 固定 seed 批量：胜率/TTK/残血；装备差距 | 无（CLI） | 平衡验证 |

## 战斗/玩家（保留但冻结）

| 入口 | 验证什么 | 截图 | 状态 |
|---|---|---|---|
| `python experiments/monster_spike.py --fight --shot` | 6 怪同屏、独立 clip、玩家攻击/掉落/词缀/W1–W3 Boss | `docs/monster_spike.png` | 保留 |
| `python experiments/riftward_play.py --shot` | 玩家 WASD/实体/HP/药水/16 波/Boss AOE/仇恨 | `docs/riftward_play.png` | 冻结，不再投入内容 |
| `python experiments/riftward_survivors.py --shot` | 俯视幸存者：自动索敌/刷怪/XP/三选一/10:00 Boss | `docs/riftward_survivors.png` | 冻结，自动到 600s Boss |

## 引擎能力

| 入口 | 验证什么 | 截图 |
|---|---|---|
| `python experiments/gltfward.py`（或 `monster_spike.py`） | glTF 每实例动画、独立 skin | `docs/monster_spike.png` |
| `python experiments/cave_walk_spike.py` | 3D 洞穴、体素碰撞、跟随相机、3D FOV | `docs/cave_walk_spike.png` |
| `python experiments/monster_civil_war.py --ffa` | 高度场地形 + 30 实例贴地；地形绘制/贴地成本 | `docs/monster_ffa.png` |
| `python experiments/neural_triptych.py` | 神经 SR / 纹理降噪 / 阴影降噪 PSNR+耗时 | `docs/neural_triptych.png` |
| `python experiments/monster_spike.py --neural --shot` | 神经材质进 B 场景（SR 地面/降噪背墙/阴影贴片） | `docs/monster_spike_neural.png` |

## 未完成清单

未做完/冻结的内容见 [`riftward_未完成清单.md`](riftward_未完成清单.md)；不要拿验证 spike 当完成品。

## 发版

- 0.9.9：3D FOV / DDA / 3D pathing
- 0.9.10：glTF 每实例动画 / 体素碰撞
- 0.9.11：TRPG 战斗适配 / loot_core 词缀
- 0.9.12：技能点 / Boss / 3v3+1v6 平衡台
- 0.9.13：收尾版；只补 `night_witch` 数值，不包含玩家/地形玩法；未完成项见上

## 运行前提

```bash
# 引擎源码在 PYTHONPATH；demos venv
cd D:/projects/repos/3dworld-demos
PYTHONPATH=D:/projects/repos/3dworld ./.venv/Scripts/python.exe experiments/<name>.py
```
