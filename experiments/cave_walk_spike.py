# -*- coding: utf-8 -*-
"""P3 洞穴行走 spike：真 3D 洞穴 + 球体碰撞 + 跟随相机 + 3D FOV 计数。

不是完整游戏：没有怪、没有战斗、没有掉落。只验证四件事：
1. `logic.voxel.cave_occupancy` 的洞能渲染出来（贪心网格 + 顶点色 AO）；
2. `logic.voxel_collision.move_sphere` 能挡住墙/地面，不穿地；
3. 相机跟随玩家，而不是固定机位；
4. `logic.fov3d` 在移动时刷新，HUD 能报可见格数。

用法::

    python experiments/cave_walk_spike.py
    python experiments/cave_walk_spike.py --smoke 3
    python experiments/cave_walk_spike.py --shot

按键：WASD 移动  SPACE 跳  拖动旋转  滚轮缩放  R 回出生点  ESC 退出
"""
from __future__ import annotations

import math
import sys
import time

import pyglet
from pyglet.gl import GL_DEPTH_TEST, GL_TRIANGLES, glClearColor, glEnable
from pyglet.graphics.shader import Shader, ShaderProgram

from world3d.engine.app import EngineApp, run
from world3d.engine.camera import OrbitCamera
from world3d.engine.geometry import MeshData  # noqa: F401  (类型说明用)
from world3d.logic import voxel
from world3d.logic.fov3d import Fov3DCache
from world3d.logic.voxel_collision import move_sphere, solid_at

W, H, D = 32, 16, 32
SEED = 7
RADIUS = 0.35
GRAVITY = -18.0
SHOTS = ((2.5, 'docs/cave_walk_spike.png'),)

VERTEX_SRC = '''#version 330 core
in vec3 position;
in vec4 colors;
uniform WindowBlock { mat4 projection; mat4 view; } window;
out vec4 v_col;
void main() {
    v_col = colors;
    gl_Position = window.projection * window.view * vec4(position, 1.0);
}'''

FRAGMENT_SRC = '''#version 330 core
in vec4 v_col;
out vec4 final_colors;
void main() { final_colors = v_col; }'''


def build_cave(seed=SEED):
    occ = voxel.cave_occupancy(seed, W, H, D)
    md = voxel.cave_mesh_greedy(occ, seed=seed, w=W, h=H, d=D)
    return occ, md


def find_spawn(occ):
    """找一个头顶空、脚下实心的格子；从中心向外扫。"""
    cx, cz = W // 2, D // 2
    for r in range(0, max(W, D)):
        for y in range(H - 2, 1, -1):
            for dz in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    x, z = cx + dx, cz + dz
                    if not (0 <= x < W and 0 <= z < D):
                        continue
                    if (solid_at(occ, W, H, D, x, y, z)
                            or solid_at(occ, W, H, D, x, y + 1, z)
                            or not solid_at(occ, W, H, D, x, y + 2, z)
                            or not solid_at(occ, W, H, D, x, y - 1, z)):
                        continue
                    return (x + 0.5, y + 0.5, z + 0.5)
    return (W * 0.5, H * 0.5, D * 0.5)


class CaveWalkApp(EngineApp):
    TITLE = 'cave walk spike · voxel collision + follow camera + 3D FOV'
    HELP = 'WASD move  SPACE jump  drag orbit  wheel zoom  R respawn  ESC quit'
    SHOTS = SHOTS

    def setup(self):
        glClearColor(0.015, 0.02, 0.03, 1.0)
        glEnable(GL_DEPTH_TEST)
        self.occ, md = build_cave()
        self.tri = md.triangle_count
        self.program = ShaderProgram(Shader(VERTEX_SRC, 'vertex'),
                                     Shader(FRAGMENT_SRC, 'fragment'))
        self.vlist = self.program.vertex_list_indexed(
            md.vertex_count, GL_TRIANGLES, md.indices,
            position=('f', md.positions), colors=('f', md.colors))
        self.spawn = find_spawn(self.occ)
        self.pos = list(self.spawn)
        self.vel = [0.0, 0.0, 0.0]
        self.on_ground = True
        self.keys = set()
        self.fov = Fov3DCache(radius=8)
        self.fov_t = 0.0
        self.fov.update(self.opaque, (int(self.pos[0]), int(self.pos[1]), int(self.pos[2])))
        self.camera = OrbitCamera(target=self.pos, yaw=35.0, pitch=5.0,
                                  dist=3.0, dist_range=(1.8, 8.0), fov=70.0, far=200.0)

    def opaque(self, x, y, z):
        return solid_at(self.occ, W, H, D, x, y, z)

    def update(self, dt):
        # 水平输入按相机 yaw 转世界方向
        f = 0.0
        r = 0.0
        key = pyglet.window.key
        if key.W in self.keys or key.UP in self.keys:
            f += 1.0
        if key.S in self.keys or key.DOWN in self.keys:
            f -= 1.0
        if key.D in self.keys or key.RIGHT in self.keys:
            r += 1.0
        if key.A in self.keys or key.LEFT in self.keys:
            r -= 1.0
        yaw = math.radians(self.camera.yaw)
        fx, fz = math.sin(yaw), math.cos(yaw)
        # 相机在 +Z 一侧看 -Z：前向取 (-fx, -fz)，右向取 (fz, -fx)
        mx = f * -fx + r * fz
        mz = f * -fz + r * -fx
        ln = math.hypot(mx, mz)
        speed = 4.2
        if ln > 1e-6:
            mx, mz = mx / ln * speed, mz / ln * speed
        else:
            mx = mz = 0.0
        self.vel[0], self.vel[2] = mx, mz
        self.vel[1] += GRAVITY * dt
        delta = (self.vel[0] * dt, self.vel[1] * dt, self.vel[2] * dt)
        new, hit = move_sphere(self.occ, W, H, D, self.pos, RADIUS, delta,
                               substeps=max(2, int(max(abs(delta[0]), abs(delta[1]),
                                                       abs(delta[2])) / 0.15)))
        self.pos = list(new)
        if hit[1]:
            self.vel[1] = 0.0
            self.on_ground = self.vel[1] == 0.0
        # 相机跟随（指数平滑，避免瞬移）
        k = 1.0 - math.exp(-9.0 * dt)
        tx = self.camera.target[0] + (self.pos[0] - self.camera.target[0]) * k
        ty = self.camera.target[1] + (self.pos[1] + 0.55 - self.camera.target[1]) * k
        tz = self.camera.target[2] + (self.pos[2] - self.camera.target[2]) * k
        self.camera.set_target((tx, ty, tz))
        # FOV 每 0.2s 刷新（精确模式半径 8，本机 ~14ms；不每帧算）
        self.fov_t += dt
        if self.fov_t >= 0.2:
            self.fov_t = 0.0
            self.fov.update(self.opaque, (int(self.pos[0]), int(self.pos[1]),
                                          int(self.pos[2])))

    def render(self):
        aspect = self.window.width / max(1, self.window.height)
        self.window.clear()
        self.window.projection = self.camera.projection(aspect)
        self.window.view = self.camera.view_matrix()
        self.program.use()
        self.vlist.draw(GL_TRIANGLES)

    def on_key_press(self, symbol, modifiers):
        self.keys.add(symbol)
        if symbol == pyglet.window.key.SPACE and self.on_ground:
            self.vel[1] = 6.0
            self.on_ground = False
        elif symbol == pyglet.window.key.R:
            self.pos = list(self.spawn)
            self.vel = [0.0, 0.0, 0.0]
            self.camera.set_target(self.spawn)
        return None

    def on_key_release(self, symbol, modifiers):
        self.keys.discard(symbol)
        return None

    def on_mouse_drag(self, x, y, dx, dy, buttons, modifiers):
        self.camera.orbit(dx, dy)

    def on_mouse_scroll(self, x, y, scroll_x, scroll_y):
        self.camera.zoom(scroll_y)

    def status_text(self):
        pos = f'({self.pos[0]:.1f},{self.pos[1]:.1f},{self.pos[2]:.1f})'
        return (f'cave {W}x{H}x{D} seed={SEED} tri={self.tri}  '
                f'pos={pos}  fov={len(self.fov.cells)}  {self.fps:.0f}fps  '
                f'[WASD/SPACE/R]')


def main(argv=None):
    return run(CaveWalkApp, argv)


if __name__ == '__main__':
    sys.exit(main())
