# Contactward 能力反哺清单

> 2026-11-25。口径：跨机通用结论不带机名；**〔本机 @SIWPAN〕**标注本机时点实测，换机 / 换版本后需复测。
> 状态三态：✅ 已验证 / ⏳ 进行中 / ❌ 未做（写明理由）。

## 0. 结果

按全哥定的「先做 demo，过程中实现的能力反哺引擎」执行完毕：能力已从演示仓
上提到引擎仓，`examples/contactward.py` 现在是薄壳，只负责渲染与 CLI。

| 项 | 状态 | 证据 |
|---|---|---|
| 能力本体上提 `world3d/anim/contact_ik.py` | ✅ | 四函数契约原样迁移，纯 math、零 GL、零新增运行时依赖 |
| 引擎单测 `tests/test_contact_ik.py` | ✅ | 13/13，`ALL_CONTACT_IK_TESTS_PASSED`；已注册进 `scripts/run_all_tests.py`（57 模块 / 695 用例全绿） |
| 引擎门禁 `scripts/verify.py` | ✅ | 15 条门禁全过，`VERIFY_OK` |
| 版本号 | ✅ | `pyproject.toml` / `world3d/engine/__init__.py` = 0.9.7；`VERSION` = 2026.11.25.1；`CHANGELOG.md` 有 `[0.9.7]` 段 |
| demo 退薄壳 | ✅ | `contactward.py` 删除顶部纯逻辑段，改为 import `world3d.anim.contact_ik` |
| 依赖口径 | ✅ | `requirements.txt` 升到 `3dworld>=0.9.7,<1.0`；`docs/依赖与版本.md` 顶部标注历史口径 |
| 冒烟与剧照 | ✅ | `--smoke 3` / `--shot` 均 `EXIT_OK`，`docs/contactward_01/02.png` |

〔本机 @SIWPAN〕demos venv：Python 3.13.14 + 可编辑安装的 `3dworld` 0.9.7
（`direct_url.json` 指向本地引擎仓），窗口 1280×720。

## 1. 上提后的接口契约

```
gait_targets(t, g=GAIT) -> (root, feet, contacts, anchors)
contact_lock(feet, contacts, anchors) -> feet_locked
two_bone_ik(hip, foot, l1, l2, pole=(1,0,0)) -> (knee, reachable_foot, clamped)
solve_pose(t, lock=True, g=GAIT) -> {'joints', 'contacts', 'anchors', 'stats'}
```

四函数在引擎与 demo 之间保持同一签名和返回结构；demo 侧 `--selfcheck` 只做
“模块可达 + 锚定滑移归零”的轻量冒烟，完整 13 项断言由引擎侧承担。

## 2. torch / CUDA：暂不纳入本能力

- 〔本机 @SIWPAN〕GPU 为 NVIDIA GeForce RTX 3050 6GB Laptop（驱动 621.24）；
  demos venv 当前**没有 torch**。装的话还要对齐 CUDA 与 PyTorch 构建版本。
- `contact_ik` 是 200 行纯 math 链，塞进 torch 只会把“headless 零依赖、可无窗口
  断言”的优势换成 GB 级安装成本；对本能力是负优化。
- **CNN 同理**：若下一步做“图像/视频 → 2D 关键点热图 / 人体mask / 单目深度”，
  CNN 是正解；但它属于**感知/推理**能力，不是 `contact_ik` 的几何求解能力。
  建议与 torch/CUDA 一起放在 optional extra 的新 capability（例如
  `world3d/anim/torch_pose.py`），先定输入输出契约与权重许可，再谈接入。
- 若要做 GPU 批量 IK / 神经动捕，同样另起 capability（例如
  `world3d/anim/torch_ik.py`），走 optional extra（`3dworld[torch]`），不污染核心 wheel。
  **状态：⏳ 未做，等全哥指定具体能力目标（CNN 感知 / GPU 批量 IK / 二者组合）。**

## 3. 明确不做

- ❌ 不 vendor `FlowHMR/third_party` 的任何代码、权重或模型文件；只参考「接触规划 / 足底锁定 / 双足 IK」的问题定义。
- ❌ 不引入 Kimodo 原生扩展、SMPL-H / MANO 模型与相应非商用许可。
- ❌ 不在 demo 里假装做了视频动捕：输入是程序合成步态，输出是真实 IK 与滑移统计。
