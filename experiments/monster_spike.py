# -*- coding: utf-8 -*-
"""最小可视化 spike：6 只 GLTF 怪物同屏，各自播不同 clip。

目的只有一个：验证 ``GLTFAnimator`` 的“每实例独立状态”在真实渲染里成立，
不是只会在关节矩阵断言里成立。每只怪都独立 ``GLTF.load`` 一次，拥有自己的
scene/node_map/skin/animator；不用共享 skin 的偷懒做法。

用法::

    python experiments/monster_spike.py              # 交互
    python experiments/monster_spike.py --smoke 3    # 冒烟
    python experiments/monster_spike.py --shot       # 抓一张到 docs/monster_spike.png

资产来自 ``assets/monsters/cache/``；缺失时先跑
``python scripts/fetch_monsters.py``。
"""
from __future__ import annotations

import os
import sys

import pyglet

from world3d.engine.app import EngineApp, run
from world3d.engine.camera import OrbitCamera
from world3d.engine.env import LightEnvironment
from world3d.engine.geometry import plane
from world3d.engine.gltf import GLTF
from world3d.engine.gltf_anim import GLTFAnimator
from world3d.engine.material import Material
from world3d.engine.mesh import Mesh, SkinnedMesh
from world3d.engine.renderer import Renderer
from world3d.engine.scene import Node, Scene
from world3d.engine.shaders import get
from world3d.engine.skin import make_skin_from_gltf
DEMOS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(DEMOS_ROOT, 'assets', 'monsters', 'cache')
SHOTS = ((2.2, 'docs/monster_spike.png'),)

# id / file / 初始 clip / 站位（6 只，3×2）
ROSTER = (
    ('orc_legionary', 'orc_legionary.glb', 'Idle', (-7.5, 0.0, 0.0)),
    ('orc_archer', 'orc_archer.glb', 'Attack', (-4.5, 0.0, 0.0)),
    ('orc_shaman', 'orc_shaman.glb', 'Special', (-1.5, 0.0, 0.0)),
    ('orc_champion', 'orc_champion.glb', 'Walk', (1.5, 0.0, 0.0)),
    ('tomb_mummy', 'tomb_mummy.glb', 'Hit', (4.5, 0.0, 0.0)),
    ('werewolf_captain', 'werewolf_captain.glb', 'Run', (7.5, 0.0, 0.0)),
)


class Monster:
    def __init__(self, mid, file, clip, pos, env, scene_root):
        path = os.path.join(CACHE, file)
        if not os.path.isfile(path):
            raise SystemExit(
                f'[monster_spike] 缺少资产 {path}\n'
                '先运行: python scripts/fetch_monsters.py')
        self.id = mid
        self.gltf = GLTF.load(path)
        self.scene, pending, nmap = self.gltf.build_scene_ex()
        self.scene.environment = env
        self.scene.root.update_world(force=True)
        skins = self.gltf.skins()
        self.skin = make_skin_from_gltf(self.gltf, nmap, 0) if skins else None
        prog_pbr = get('pbr')
        prog_skin = get('pbr_skin') if self.skin else None
        self.meshes = []
        for node, md, mat_idx in pending:
            mat = self._material(mat_idx)
            if self.skin is not None and md.skinned:
                m = SkinnedMesh(md, prog_skin, self.skin, mat)
            else:
                m = Mesh(md, prog_pbr, mat)
            node.drawable = m
            self.meshes.append(m)
        self.tri = sum(m.data.triangle_count for m in self.meshes)
        self.scene.invalidate()
        self.animator = GLTFAnimator(self.gltf, nmap)
        self.animator.set_clip(clip)
        self.animator.update(0.0)
        self.wrapper = Node(name=mid, translation=pos)
        self.wrapper.add(self.scene.root)
        scene_root.add(self.wrapper)
        # 不同包单位不统一：骷髅/兽人 ~2.5m，木乃伊/狼人只有 ~0.15m。
        # 用 GLTF 节点世界矩阵算高度，归一到 2.4m，避免“四个大人 + 两个跳蚤”。
        h = self._local_height(pending)
        if h > 1e-6:
            s = 2.4 / h
            self.wrapper.scale = (s, s, s)
            self.wrapper.mark_dirty()

    @staticmethod
    def _local_height(pending):
        """网格原始 Y 跨度；不乘节点矩阵（部分包的 armature 单位不可靠）。"""
        INF = float('inf')
        mn, mx = INF, -INF
        for _node, md, _ in pending:
            pos = md.positions
            for i in range(1, len(pos), 3):
                mn, mx = min(mn, pos[i]), max(mx, pos[i])
        return (mx - mn) if mn != INF else 0.0

    def _material(self, mat_idx):
        from world3d.engine.texture import material_from_gltf
        try:
            m = material_from_gltf(self.gltf, mat_idx)
            m.name = f'{self.id}_m{mat_idx}'
        except Exception as exc:                        # noqa: BLE001
            print(f'[monster_spike] {self.id} texture skipped: {type(exc).__name__}: {exc}')
            m = Material(name=f'{self.id}_m{mat_idx}', base_color=(0.55, 0.55, 0.55))
        if m.base_tex is None and m.mr_tex is None:
            m.metallic = min(m.metallic, 0.2)
            m.roughness = max(m.roughness, 0.45)
        return m

    def update(self, dt):
        self.animator.update(dt)

    def reset(self):
        self.animator.t = 0.0
        self.animator.restore_bind()
        self.animator.apply()


class MonsterSpikeApp(EngineApp):
    TITLE = 'monster spike · 6 GLTF monsters / independent clips'
    HELP = ('1-6 select  [ ] clip  R reset  SPACE pause  '
            'drag orbit  wheel zoom  ESC quit')
    SHOTS = SHOTS

    def setup(self):
        w, h = self.window.width, self.window.height
        self.env = LightEnvironment(
            sun_dir=(0.42, 0.68, 0.38), sun_color=(1.0, 0.95, 0.86),
            sun_intensity=1.8, ibl_intensity=0.8,
            sky_zenith=(0.10, 0.17, 0.26), sky_horizon=(0.28, 0.34, 0.42),
            sky_ground=(0.07, 0.075, 0.08)).bake()
        self.renderer = Renderer(w, h, environment=self.env)
        self.scene = Scene(name='monster_spike', environment=self.env)
        self.scene.use_spatial_hash = False

        self.monsters = []
        for mid, file, clip, pos in ROSTER:
            self.monsters.append(Monster(mid, file, clip, pos, self.env,
                                         self.scene.root))
        self.scene.root.update_world(force=True)
        # 地面：程序化 plane，不引外部贴图
        floor_mat = Material(name='spike_floor', base_color=(0.16, 0.18, 0.21),
                             roughness=0.92, metallic=0.0)
        floor = Mesh(plane(40.0, 24.0, segs=1), get('pbr'), floor_mat)
        self.scene.add(Node('floor', drawable=floor))

        self.camera = OrbitCamera(target=(0.0, 1.2, 0.0), yaw=90.0, pitch=10.0,
                                  dist=15.0, dist_range=(8.0, 45.0),
                                  fov=55.0, far=300.0)
        self.selected = 0
        self.paused = False

    def update(self, dt):
        if self.paused:
            return
        for m in self.monsters:
            m.update(dt)
        self.scene.root.update_world()

    def render(self):
        aspect = self.window.width / max(1, self.window.height)
        self.renderer.render(self.camera, self.scene, aspect=aspect,
                             window=self.window)

    def on_key(self, symbol, modifiers):
        key = pyglet.window.key
        if key._1 <= symbol <= key._6:
            self.selected = min(5, symbol - key._1)
            return None
        m = self.monsters[self.selected]
        if symbol == key.BRACKETLEFT:
            names = m.animator.clip_names
            i = names.index(m.animator.clip_names[m.animator.clip_i]) if names else 0
            m.animator.set_clip((i - 1) % max(1, len(names)))
            return None
        if symbol == key.BRACKETRIGHT:
            names = m.animator.clip_names
            i = names.index(m.animator.clip_names[m.animator.clip_i]) if names else 0
            m.animator.set_clip((i + 1) % max(1, len(names)))
            return None
        if symbol == key.R:
            for mm in self.monsters:
                mm.reset()
            return None
        if symbol == key.SPACE:
            self.paused = not self.paused
            return None
        return pyglet.event.EVENT_UNHANDLED

    def on_mouse_drag(self, x, y, dx, dy, buttons, modifiers):
        self.camera.orbit(dx, dy)

    def on_mouse_scroll(self, x, y, scroll_x, scroll_y):
        self.camera.zoom(scroll_y)

    def status_text(self):
        bits = []
        for i, m in enumerate(self.monsters):
            name = m.animator.clip_names[m.animator.clip_i] if m.animator.clips else '-'
            mark = '*' if i == self.selected else ' '
            bits.append(f'{mark}{m.id}:{name} t={m.animator.t:.2f}')
        state = 'paused' if self.paused else f'{self.fps:.0f}fps'
        return '  '.join(bits) + f'  | {state}'


def main(argv=None):
    return run(MonsterSpikeApp, argv)


if __name__ == '__main__':
    sys.exit(main())
