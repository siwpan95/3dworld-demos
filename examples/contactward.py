# -*- coding: utf-8 -*-
"""《锁境 / Contactward》—— 首个消费 ``anim/contact_ik`` 的薄壳 demo。

**为什么值得单独一个 demo**
----------------------------
``world3d`` 已有 ``logic/choreography.arm_ik``（两连杆机械臂）与
``anim/ozz_lite``（骨架/clip/蒙皮），但此前没有“脚底接触约束”这条腿的能力。
该能力已按 `docs/contactward_能力反哺.md` 上提为 ``world3d/anim/contact_ik``
（引擎 0.9.7，13 项零 GL 单测）；本文件现在是薄壳，只做渲染与 CLI：

    左（RAW）：支撑脚绑在骨盆局部坐标上 —— 一步滑掉一个 stride
    右（LOCK）：支撑脚锚定在世界坐标 —— 落地后不动，摆动相才抬起前摆

能力链路 ``gait_targets → contact_lock → two_bone_ik → solve_pose`` 全部来自
引擎，红色误差线画出“踝 → 世界锚点”的滑移量。

来源记账：问题定义参考 ``FlowHMR/third_party`` 的接触规划术语，**算法自研，
零第三方代码 / 权重 / 原生扩展**。

用到的引擎 API
--------------
``world3d.anim.contact_ik`` + ``world3d.logic.camera.OrbitCamera``
+ ``world3d.platform.app.DemoApp``（``--smoke/--shot/--flag`` + 截图 + HUD）。

用法::

    python examples/contactward.py                 正常放映（7.2s 四步循环）
    python examples/contactward.py --smoke 2       冒烟（2s 自动关）
    python examples/contactward.py --shot          抓剧照到 docs/contactward_01/02.png
    python examples/contactward.py --selfcheck     薄壳自检（引擎侧 13 项另跑）

控制：拖动=转视角  滚轮=缩放  SPACE=暂停  R=重置时间  ESC=退出
"""
from __future__ import annotations

import sys

import pyglet
from pyglet.gl import (GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT, GL_DEPTH_TEST,
                       GL_LINES, GL_POINTS, glClear, glClearColor, glEnable)
from pyglet.graphics.shader import Shader, ShaderProgram
from pyglet.math import Mat4, Vec3
from pyglet.window import key

# 不要加 sys.path 引导：引擎由 pip install 3dworld 提供（见 requirements.txt）。
from world3d.logic.camera import OrbitCamera                 # noqa: E402
from world3d.platform.app import DemoApp, orbit_camera_input, run  # noqa: E402

# ---------------------------------------------------------------- 能力层 --
# 能力本体已上提引擎 0.9.7：world3d.anim.contact_ik（引擎侧 13 项零 GL 单测覆盖）。
# 本文件只保留渲染层 + 轻量自检，薄壳消费引擎能力。
from world3d.anim.contact_ik import GAIT, SIDES, solve_pose  # noqa: E402


def selfcheck():
    """薄壳自检：引擎模块可达 + 锚定后滑移归零（完整 13 项在引擎侧）。"""
    pose = solve_pose(1.37, lock=True)
    assert 'anchors' in pose and 'stats' in pose
    assert pose['stats']['slip_after'] < 1e-9
    print('[contactward] engine contact_ik reachable, slip=0')
    print('ALL_CONTACTWARD_TESTS_PASSED')
    return 0


# ---------------------------------------------------------------- 渲染层 --
LINE_VERT = '''#version 330 core
in vec3 position;
uniform WindowBlock {
    mat4 projection;
    mat4 view;
} window;
void main() {
    gl_Position = window.projection * window.view * vec4(position, 1.0);
    gl_PointSize = 9.0;
}'''

LINE_FRAG = '''#version 330 core
out vec4 final_colors;
uniform vec4 u_color;
void main() { final_colors = u_color; }'''

POINT_VERT = '''#version 330 core
in vec3 position;
in vec4 color;
uniform WindowBlock {
    mat4 projection;
    mat4 view;
} window;
uniform float u_point_size;
out vec4 v_color;
void main() {
    v_color = color;
    gl_Position = window.projection * window.view * vec4(position, 1.0);
    gl_PointSize = u_point_size;
}'''

POINT_FRAG = '''#version 330 core
in vec4 v_color;
out vec4 final_colors;
void main() { final_colors = v_color; }'''

BONES = (
    ('root', 'hipL'), ('root', 'hipR'),
    ('hipL', 'kneeL'), ('kneeL', 'ankleL'),
    ('hipR', 'kneeR'), ('kneeR', 'ankleR'),
    ('root', 'shoulderL'), ('root', 'shoulderR'),
    ('shoulderL', 'elbowL'), ('elbowL', 'handL'),
    ('shoulderR', 'elbowR'), ('elbowR', 'handR'),
    ('shoulderL', 'shoulderR'),
    ('shoulderL', 'head'), ('shoulderR', 'head'),
)
JOINTS = ('root', 'head') + tuple(
    part + side for side in SIDES
    for part in ('hip', 'knee', 'ankle', 'shoulder', 'elbow', 'hand'))
RAW_COLOR = (1.00, 0.62, 0.28, 1.0)
LOCK_COLOR = (0.32, 0.88, 0.72, 1.0)
CONTACT_COLOR = (1.00, 0.32, 0.34, 1.0)
SWING_COLOR = (0.45, 0.50, 0.60, 1.0)
GRID_COLOR = (0.24, 0.28, 0.35, 1.0)


class Contactward(DemoApp):
    TITLE = 'CONTACTWARD - contact-constrained biped IK'
    HELP = ('drag orbit  wheel zoom  SPACE pause  R reset  ESC quit')
    SHOTS = ((2.4, 'docs/contactward_01.png'),
             (5.6, 'docs/contactward_02.png'))
    DURATION = 8 * GAIT['step']       # 四步 = 两个完整周期，回环无缝
    FOV = 52.0

    def setup(self):
        glEnable(GL_DEPTH_TEST)
        self.line_prog = ShaderProgram(Shader(LINE_VERT, 'vertex'),
                                       Shader(LINE_FRAG, 'fragment'))
        self.point_prog = ShaderProgram(Shader(POINT_VERT, 'vertex'),
                                        Shader(POINT_FRAG, 'fragment'))
        self.cam = OrbitCamera(target=Vec3(1.0, 0.9, 0.0), yaw=26.0, pitch=10.0,
                               dist=5.2, dist_range=(2.5, 20.0))
        orbit_camera_input(self, self.cam)
        self._build_grid()
        self.figures = []
        for lane_z, color in ((-0.85, RAW_COLOR), (0.85, LOCK_COLOR)):
            self.figures.append({
                'z': lane_z,
                'color': color,
                'bones': self.line_prog.vertex_list(
                    len(BONES) * 2, GL_LINES,
                    position=('f', [0.0] * len(BONES) * 6)),
                'joints': self.point_prog.vertex_list(
                    len(JOINTS), GL_POINTS,
                    position=('f', [0.0] * len(JOINTS) * 3),
                    color=('f', [0.0] * len(JOINTS) * 4)),
                'feet': self.point_prog.vertex_list(
                    2, GL_POINTS,
                    position=('f', [0.0] * 6), color=('f', [0.0] * 8)),
                # 支撑脚踝 -> 世界锚点的红色误差线，RAW 会长，LOCK 长度为 0
                'slip': self.line_prog.vertex_list(
                    4, GL_LINES, position=('f', [0.0] * 12)),
            })
        self.stats = solve_pose(0.0, lock=True)['stats']
        print('[contactward] ready: bones=%d joints=%d lanes=2' %
              (len(BONES), len(JOINTS)))

    def _build_grid(self):
        pos = []
        for i in range(-3, 19):
            x = i * 0.65
            pos.extend((x, 0.0, -2.4, x, 0.0, 2.4))
        for i in range(-4, 5):
            z = i * 0.6
            pos.extend((-1.95, 0.0, z, 12.0, 0.0, z))
        self.grid = self.line_prog.vertex_list(
            len(pos) // 3, GL_LINES, position=('f', pos))

    def _update_figure(self, fig, pose):
        joints = {name: (p[0], p[1], p[2] + fig['z'])
                  for name, p in pose['joints'].items()}
        bp = []
        for a, b in BONES:
            bp.extend(joints[a])
            bp.extend(joints[b])
        fig['bones'].position[:] = bp

        jp, jc = [], []
        for name in JOINTS:
            jp.extend(joints[name])
            jc.extend(fig['color'])
        fig['joints'].position[:] = jp
        fig['joints'].color[:] = jc

        fp, fc = [], []
        for s, side in enumerate(SIDES):
            fp.extend(joints['ankle' + side])
            fc.extend(CONTACT_COLOR if pose['contacts'][s] > 0.5
                      else SWING_COLOR)
        fig['feet'].position[:] = fp
        fig['feet'].color[:] = fc

        sp = []
        for s, side in enumerate(SIDES):
            ankle = joints['ankle' + side]
            anchor = pose['anchors'][s]
            anchor = (anchor[0], anchor[1], anchor[2] + fig['z'])
            sp.extend(ankle)
            sp.extend(anchor if pose['contacts'][s] > 0.5 else ankle)
        fig['slip'].position[:] = sp

    def update(self, dt):
        if self.paused:
            return
        raw = solve_pose(self.time, lock=False)
        locked = solve_pose(self.time, lock=True)
        self.stats = locked['stats']
        self._update_figure(self.figures[0], raw)
        self._update_figure(self.figures[1], locked)
        rx = raw['joints']['root'][0]
        self.cam.target = Vec3(rx, 0.9, 0.0)

    def render(self):
        w, h = self.window.width, self.window.height
        glClearColor(0.06, 0.07, 0.10, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        self.window.projection = Mat4.perspective_projection(
            w / max(1, h), z_near=0.1, z_far=200.0, fov=self.FOV)
        self.window.view = self.cam.view_matrix()

        self.line_prog.use()
        self.line_prog['u_color'] = GRID_COLOR
        self.grid.draw(GL_LINES)
        for fig, col in zip(self.figures, (RAW_COLOR, LOCK_COLOR)):
            self.line_prog['u_color'] = col
            fig['bones'].draw(GL_LINES)
        self.line_prog['u_color'] = CONTACT_COLOR
        for fig in self.figures:
            fig['slip'].draw(GL_LINES)

        self.point_prog.use()
        for fig in self.figures:
            self.point_prog['u_point_size'] = 8.0
            fig['joints'].draw(GL_POINTS)
            self.point_prog['u_point_size'] = 16.0
            fig['feet'].draw(GL_POINTS)

    def on_key(self, symbol, modifiers):
        if symbol == key.R:
            self.time = 0.0
        return None

    def status_text(self):
        s = self.stats
        return (f'amber RAW {s["slip_before"]:.3f}m -> teal LOCK '
                f'{s["slip_after"]:.3f}m  contact {s["contact_frames"]}/2'
                f'  clamps {s["clamps"]}  t={self.time:4.1f}s')


if __name__ == '__main__':
    if '--selfcheck' in sys.argv:
        sys.exit(selfcheck())
    run(Contactward)
