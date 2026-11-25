# -*- coding: utf-8 -*-
"""最小可视化 spike：6 只 GLTF 怪物同屏，各自播不同 clip。

目的只有一个：验证 ``GLTFAnimator`` 的“每实例独立状态”在真实渲染里成立，
不是只会在关节矩阵断言里成立。每只怪都独立 ``GLTF.load`` 一次，拥有自己的
scene/node_map/skin/animator；不用共享 skin 的偷懒做法。

用法::

    python experiments/monster_spike.py              # 交互
    python experiments/monster_spike.py --smoke 3    # 冒烟
    python experiments/monster_spike.py --shot       # 抓一张到 docs/monster_spike.png
    python experiments/monster_spike.py --neural     # 神经材质版（需 torch 权重）
    python experiments/monster_spike.py --fight      # 自动攻击（截图/冒烟用）
    python experiments/monster_spike.py --wave 3 --fight --shot  # 精英 Boss

``--neural`` 用 marble 权重：地面是神经 SR 纹理、背墙是神经降噪纹理、
地面阴影贴片是神经阴影降噪；HUD 报对应 PSNR/耗时。普通模式不依赖 torch。

资产来自 ``assets/monsters/cache/``；缺失时先跑
``python scripts/fetch_monsters.py``。
"""
from __future__ import annotations

import os
import random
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
from world3d.logic.trpg_combat import (Combatant, LootRoller, make_boss,
                                       make_monster, resolve_attack)
DEMOS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(DEMOS_ROOT, 'assets', 'monsters', 'cache')
SHOTS = ((4.0, 'docs/monster_spike.png'),)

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
        self.combat = make_monster(mid)
        self.scene.invalidate()
        self.animator = GLTFAnimator(self.gltf, nmap)
        self.animator.set_clip(clip)
        self.animator.update(0.0)
        self.base_scale = (1.0, 1.0, 1.0)
        self.wrapper = Node(name=mid, translation=pos)
        self.wrapper.add(self.scene.root)
        scene_root.add(self.wrapper)
        # 不同包单位不统一：骷髅/兽人 ~2.5m，木乃伊/狼人只有 ~0.15m。
        # 用 GLTF 节点世界矩阵算高度，归一到 2.4m，避免“四个大人 + 两个跳蚤”。
        h = self._local_height(pending)
        if h > 1e-6:
            s = 2.4 / h
            self.base_scale = (s, s, s)
            self.wrapper.scale = self.base_scale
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

    def set_visible(self, visible):
        """Scene.drawables 只检查 drawable 节点自身，父 wrapper 隐藏不算。"""
        for n in self.scene.root.traverse():
            if n.drawable is not None:
                n.drawable.visible = bool(visible)


class MonsterSpikeApp(EngineApp):
    TITLE = 'monster spike · 6 GLTF monsters / independent clips'
    HELP = ('1-6 select  F attack  N wave  K/L skill  [ ] clip  R reset  '
            'SPACE pause  drag orbit  wheel zoom  ESC quit')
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
        self.floor_node = self.scene.add(Node('floor', drawable=floor))

        self.camera = OrbitCamera(target=(0.0, 1.2, 0.0), yaw=90.0, pitch=10.0,
                                  dist=15.0, dist_range=(8.0, 45.0),
                                  fov=55.0, far=300.0)
        self.selected = 0
        self.paused = False
        self.wave = 1
        self.max_waves = 3
        self.player = None
        self.combat_rng = random.Random(20261125)
        self.loot = LootRoller(seed=20261125)
        self.last_hit = ''
        self.last_drop = ''
        self.player = Combatant('player', 40, 14, 5, '长剑')
        self.auto_fight = bool(os.environ.get('RIFT_FIGHT'))
        self.fight_t = 0.0
        self.neural_note = ''
        start_wave = max(1, min(self.max_waves, int(os.environ.get('RIFT_WAVE', '1'))))
        for _ in range(start_wave - 1):
            self._next_wave()
        if os.environ.get('RIFT_NEURAL'):
            self._apply_neural_materials()

    def _apply_neural_materials(self):
        """把 SR / 纹理降噪 / 阴影降噪贴进 B 场景材质；权重缺失直接报错。"""
        import numpy as np
        from world3d.engine import neural_denoise, neural_shadow, neural_sr
        from world3d.engine.proctex import make_marble
        from world3d.engine.texture import from_pixels

        wd = os.environ.get('NEURAL_WEIGHTS_DIR', 'E:/torch_home/world3d')
        paths = {
            'sr': os.path.join(wd, 'neural_sr_marble.pt'),
            'den': os.path.join(wd, 'neural_denoise_marble.pt'),
            'shadow': os.path.join(wd, 'neural_shadow_terrain.pt'),
        }
        missing = [p for p in paths.values() if not os.path.isfile(p)]
        if missing:
            raise SystemExit('[monster_spike --neural] 缺权重:\n  '
                             + '\n  '.join(missing))

        def psnr_rgba(a, b):
            aa = np.frombuffer(a, np.uint8).astype(np.float32).reshape(-1, 4)[:, :3] / 255.0
            bb = np.frombuffer(b, np.uint8).astype(np.float32).reshape(-1, 4)[:, :3] / 255.0
            mse = float(((aa - bb) ** 2).mean())
            return 99.0 if mse <= 1e-12 else 10.0 * np.log10(1.0 / mse)

        def psnr_arr(a, b):
            mse = float(((a - b) ** 2).mean())
            return 99.0 if mse <= 1e-12 else 10.0 * np.log10(1.0 / mse)

        def bicubic_up(rgba, w, h):
            import torch
            import torch.nn.functional as F
            arr = np.frombuffer(rgba, np.uint8).reshape(h, w, 4).astype(np.float32) / 255.0
            t = torch.from_numpy(arr[:, :, :3].transpose(2, 0, 1).copy()).unsqueeze(0)
            y = F.interpolate(t, scale_factor=2, mode='bicubic', align_corners=False)
            rgb = y.clamp(0, 1).mul(255).round().to(torch.uint8).squeeze(0).permute(1, 2, 0).numpy()
            a = torch.from_numpy(arr[:, :, 3:4].transpose(2, 0, 1).copy()).unsqueeze(0)
            al = F.interpolate(a, scale_factor=2, mode='bilinear', align_corners=False)
            alpha = al.clamp(0, 1).mul(255).round().to(torch.uint8).squeeze(0).permute(1, 2, 0).numpy()
            return np.concatenate([rgb, alpha], axis=2).tobytes()

        # 地面：HR rock -> 48 LR -> bicubic/神经 SR -> 96 base_tex
        hr = make_marble(size=96, seed=7)['base']
        lr = neural_sr.degrade(hr, scale=2)
        bic = bicubic_up(lr, 48, 48)
        sr, sr_st = neural_sr.upscale(lr, width=48, height=48, scale=2,
                                      weights=paths['sr'])
        self.floor_node.drawable.material = Material(
            name='neural_floor', base_tex=from_pixels(96, 96, sr, 'base'),
            base_color=(1.0, 1.0, 1.0), roughness=0.88, metallic=0.0)

        # 背墙：clean rock -> 加噪 -> 神经降噪
        clean = make_marble(size=96, seed=8)['base']
        noisy = neural_denoise.add_noise(clean, sigma=25.0, seed=7)
        den, den_st = neural_denoise.denoise(noisy, width=96, height=96,
                                             sigma=25.0, weights=paths['den'])
        wall_mat = Material(name='neural_wall',
                            base_tex=from_pixels(96, 96, den, 'base'),
                            base_color=(1.0, 1.0, 1.0), roughness=0.9,
                            double_sided=True)
        wall = Mesh(plane(30.0, 8.0, segs=1), get('pbr'), wall_mat)
        self.scene.add(Node('neural_wall', translation=(0.0, 4.0, -4.0),
                            rotation=(0.70710678, 0.70710678, 0.0, 0.0),
                            drawable=wall))

        # 地面阴影贴片：单射线硬阴影 -> 神经降噪 -> 黑底 alpha 贴图
        s_clean, s_noisy = neural_shadow.shadow_pair(size=48, seed=7, rays=6, steps=28)
        s_den, sh_st = neural_shadow.denoise_shadow(s_noisy, weights=paths['shadow'])
        alpha = (np.clip(s_den, 0, 1) * 220).astype(np.uint8)
        zero = np.zeros_like(alpha)
        rgba = np.stack([zero, zero, zero, alpha], axis=2).tobytes()
        decal_mat = Material(name='neural_shadow_decal',
                             base_tex=from_pixels(48, 48, rgba, 'base'),
                             base_color=(0.0, 0.0, 0.0), roughness=1.0,
                             alpha_mode='BLEND', alpha=1.0)
        decal = Mesh(plane(12.0, 8.0, segs=1), get('pbr'), decal_mat)
        self.scene.add(Node('neural_shadow', translation=(0.0, 0.02, 0.0),
                            drawable=decal))

        self.neural_note = ('SR %.1f->%.1f %.0fms | DEN %.1f->%.1f %.0fms | '
                            'SH %.1f->%.1f %.0fms' % (
                                psnr_rgba(bic, hr), psnr_rgba(sr, hr), sr_st['last_ms'],
                                psnr_rgba(noisy, clean), psnr_rgba(den, clean),
                                den_st['last_ms'],
                                psnr_arr(s_noisy, s_clean), psnr_arr(s_den, s_clean),
                                sh_st['last_ms']))

    def _attack(self):
        m = self.monsters[self.selected]
        if not m.combat.alive:
            self.last_hit = f'{m.combat.name} 已倒下'
            return
        out = resolve_attack(self.player, m.combat, self.combat_rng)
        if out['hit']:
            tag = '暴击' if out['crit'] else '命中'
            self.last_hit = f'{tag} {out["damage"]} → {m.combat.name} HP {out["hp"]}'
        else:
            self.last_hit = f'未命中 {m.combat.name}（d20={out["roll"]}）'
        if not m.combat.alive:
            m.set_visible(False)
            self.player.gain_skill_point(1)
            drop = self.loot.drop(1)
            if drop:
                item, n, rarity, affixes = drop[0]
                self.player.equip(affixes)
                parts = []
                for name, eff in affixes.items():
                    if isinstance(eff, dict):
                        parts.extend(f'{name}(+{v}{k[0]})' for k, v in eff.items())
                    else:
                        parts.append(f'{name}+{eff}')
                fx = ','.join(parts) or '-'
                self.last_drop = f'{item} x{n} [{rarity}] {fx}'


    def _next_wave(self):
        self.wave = 1 if self.wave >= self.max_waves else self.wave + 1
        self.player.hp = self.player.max_hp
        self.last_hit = ''
        self.last_drop = ''
        boss_wave = (self.wave == self.max_waves)
        for m in self.monsters:
            m.wrapper.scale = m.base_scale
            if boss_wave:
                is_boss = (m.id == 'orc_champion')
                m.set_visible(is_boss)
                if is_boss:
                    m.combat = make_boss()
                    m.wrapper.scale = tuple(v * 1.35 for v in m.base_scale)
                else:
                    m.combat = make_monster(m.id, self.wave)
            else:
                m.set_visible(True)
                m.combat = make_monster(m.id, self.wave)
            m.reset()
        if boss_wave:
            self.selected = next(i for i, m in enumerate(self.monsters)
                                 if m.id == 'orc_champion')

    def update(self, dt):
        if self.paused:
            return
        for m in self.monsters:
            m.update(dt)
        self.scene.root.update_world()
        if self.auto_fight:
            self.fight_t += dt
            if self.fight_t >= 0.30:
                self.fight_t = 0.0
                self._attack()
                if not self.monsters[self.selected].combat.alive:
                    for i, mm in enumerate(self.monsters):
                        if mm.combat.alive:
                            self.selected = i
                            break

    def render(self):
        aspect = self.window.width / max(1, self.window.height)
        self.renderer.render(self.camera, self.scene, aspect=aspect,
                             window=self.window)

    def on_key(self, symbol, modifiers):
        key = pyglet.window.key
        if symbol == key.F:
            self._attack()
            return None
        if symbol == key.N:
            self._next_wave()
            return None
        if symbol == key.K and self.player.spend_skill('power'):
            self.last_hit = '技能点 → 攻击 +1'
            return None
        if symbol == key.L and self.player.spend_skill('precision'):
            self.last_hit = '技能点 → 伤害 +1'
            return None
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
        m = self.monsters[self.selected]
        state = 'paused' if self.paused else f'{self.fps:.0f}fps'
        note = ('  | ' + self.neural_note) if self.neural_note else ''
        hp = f'{m.combat.hp}/{m.combat.max_hp}'
        drop = (' | drop ' + self.last_drop) if self.last_drop else ''
        p = self.player
        boss = ' BOSS' if self.wave == self.max_waves else ''
        return (f'W{self.wave}/{self.max_waves}{boss} {m.id} HP{hp} '
                f'ATK+{p.attack_bonus} DMG+{p.damage_bonus} SP{p.skill_points} {state}'
                f' | {self.last_hit or "F 攻击"}{drop}' + note)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--neural' in argv:
        os.environ['RIFT_NEURAL'] = '1'
        argv.remove('--neural')
    if '--fight' in argv:
        os.environ['RIFT_FIGHT'] = '1'
        argv.remove('--fight')
    if '--wave' in argv:
        i = argv.index('--wave')
        if i + 1 >= len(argv):
            raise SystemExit('--wave needs 1..3')
        os.environ['RIFT_WAVE'] = argv[i + 1]
        del argv[i:i + 2]
    if '--weights-dir' in argv:
        i = argv.index('--weights-dir')
        if i + 1 >= len(argv):
            raise SystemExit('--weights-dir needs a directory')
        os.environ['NEURAL_WEIGHTS_DIR'] = os.path.abspath(argv[i + 1])
        del argv[i:i + 2]
    return run(MonsterSpikeApp, argv)


if __name__ == '__main__':
    sys.exit(main())
