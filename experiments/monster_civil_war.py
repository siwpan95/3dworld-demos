# -*- coding: utf-8 -*-
"""怪物内战 spike：拿掉玩家，把攻击/HP/技能点挂到怪身上，3v3 自动互殴。

为什么先做这个
--------------
玩家控制器会掩盖战斗系统的问题：目标选择、攻击节奏、死亡、技能点、掉落，
这些在“玩家一直点 F”时看起来都正常；把玩家拿掉后，6 只怪必须自己找目标、
自己走位、自己打，问题会直接暴露。

规则（最小）：
- 3v3：A = orc_legionary / orc_archer / orc_shaman；
       B = orc_champion / tomb_mummy / werewolf_captain；
- 每只怪：最近敌人为目标，距离 > 2.2 走近，进入范围每 0.9s 攻击一次；
- 击杀者 +1 技能点并自动加攻击（把玩家的成长机制挂到怪身上）；
- 死亡播放 Death clip，0.8s 后隐藏；一队全灭即结束。
- 玩家代码保留在 MonsterSpikeApp 里，这里不删，只不启用。

用法::

    python experiments/monster_civil_war.py
    python experiments/monster_civil_war.py --smoke 6
    python experiments/monster_civil_war.py --shot
    python experiments/monster_civil_war.py --boss --shot   # Boss 1v6
"""
from __future__ import annotations

import math
import os
from pyglet.gl import GL_TRIANGLES
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from monster_spike import Monster, MonsterSpikeApp  # noqa: E402
from world3d.engine.app import run  # noqa: E402
from world3d.logic.trpg_combat import make_boss, make_monster, resolve_attack  # noqa: E402

TEAM_A = ('orc_legionary', 'orc_archer', 'orc_shaman')
TEAM_B = ('orc_champion', 'tomb_mummy', 'werewolf_captain')
HOME = {
    'orc_legionary': (-7.5, 0.0, 0.0),
    'orc_archer': (-4.5, 0.0, 0.0),
    'orc_shaman': (-1.5, 0.0, 0.0),
    'orc_champion': (1.5, 0.0, 0.0),
    'tomb_mummy': (4.5, 0.0, 0.0),
    'werewolf_captain': (7.5, 0.0, 0.0),
    'orc_warchief': (0.0, 0.0, 1.8),
}
ATTACK_RANGE = 2.2
MOVE_SPEED = 2.4
ATTACK_CD = 0.9
DEATH_HOLD = 0.8


class CivilWarApp(MonsterSpikeApp):
    TITLE = 'monster civil war · 3v3 auto battle (no player)'
    HELP = '自动互殴  R reset  SPACE pause  drag orbit  wheel zoom  ESC quit'
    SHOTS = ((2.4, 'docs/monster_civil_war.png'),)

    def setup(self):
        super().setup()
        self.civil_log = []
        self.match_t = 0.0
        self.winner = None
        self.boss_mode = bool(os.environ.get('RIFT_BOSS'))
        self.ffa = bool(os.environ.get('RIFT_FFA'))
        if self.boss_mode:
            boss = Monster('orc_champion', 'orc_champion.glb', 'Idle',
                           HOME['orc_warchief'], self.env, self.scene.root)
            boss.id = 'orc_warchief'
            boss.combat = make_boss()
            boss.wrapper.scale = tuple(v * 1.45 for v in boss.base_scale)
            boss.wrapper.mark_dirty()
            self.monsters.append(boss)
            for m in self.monsters:
                m.team = 'A'
            boss.team = 'B'
        elif self.ffa:
            for i, m in enumerate(self.monsters):
                m.team = f'F{i}'
        else:
            for m in self.monsters:
                m.team = 'A' if m.id in TEAM_A else 'B'
        for m in self.monsters:
            m.ai_state = ''
            m.attack_cd = 0.0
            m.dying = 0.0
            m.kills = 0
            m.ai_state = ''
        self._reset_ai_clips()

    def _clip(self, m, name):
        """大小写不敏感切 clip；不存在的 clip 返回 False，不重置当前动画。"""
        return m.animator.set_clip(name)

    def _set_state(self, m, state):
        if getattr(m, 'ai_state', '') == state:
            return
        m.ai_state = state
        cands = {
            'idle': ('Idle', 'idle'),
            'walk': ('Walk', 'Run', 'walk'),
            'attack': ('Attack', 'attack'),
            'death': ('Death', 'dead'),
        }[state]
        for name in cands:
            if self._clip(m, name):
                return

    def _reset_ai_clips(self):
        for m in self.monsters:
            self._set_state(m, 'idle')

    def _alive(self, team):
        return [m for m in self.monsters
                if m.team == team and m.combat.alive and m.dying <= 0.0]

    @staticmethod
    def _did(m):
        return getattr(m, 'display_id', m.id)

    def _nearest(self, m):
        enemies = [e for e in self.monsters
                   if e.team != m.team and e.combat.alive and e.dying <= 0.0]
        if not enemies:
            return None
        return min(enemies, key=lambda e: (
            (e.wrapper.translation[0] - m.wrapper.translation[0]) ** 2
            + (e.wrapper.translation[2] - m.wrapper.translation[2]) ** 2))

    def _step_monster(self, m, dt):
        if not m.combat.alive:
            m.dying = max(0.0, m.dying - dt)
            if m.dying <= 0.0:
                m.set_visible(False)
            return
        target = self._nearest(m)
        if target is None:
            return
        tid = self._did(target)
        if getattr(m, 'target_id', '') != tid:
            m.target_id = tid
            self.civil_log.append(f'{self._did(m)} 锁定 {tid}')
            self.civil_log = self.civil_log[-4:]
        mx, mz = m.wrapper.translation[0], m.wrapper.translation[2]
        tx, tz = target.wrapper.translation[0], target.wrapper.translation[2]
        dx, dz = tx - mx, tz - mz
        dist = math.hypot(dx, dz)
        if dist > ATTACK_RANGE:
            step = min(MOVE_SPEED * dt, dist - ATTACK_RANGE)
            if dist > 1e-6:
                m.wrapper.translation = (mx + dx / dist * step,
                                         m.wrapper.translation[1],
                                         mz + dz / dist * step)
                m.wrapper.mark_dirty()
            self._set_state(m, 'walk')
            return
        self._set_state(m, 'attack')
        m.attack_cd -= dt
        if m.attack_cd > 0.0:
            return
        m.attack_cd = ATTACK_CD
        out = resolve_attack(m.combat, target.combat, self.combat_rng)
        if out['hit']:
            tag = '暴击' if out['crit'] else '命中'
            self.civil_log.append(
                f"{self._did(m)} {tag} {out['damage']}→{self._did(target)} HP{out['hp']}")
        else:
            self.civil_log.append(f"{self._did(m)} miss→{self._did(target)}")
        self.civil_log = self.civil_log[-4:]
        if not target.combat.alive:
            target.dying = DEATH_HOLD
            self._set_state(target, 'death')
            m.kills += 1
            m.combat.gain_skill_point(1)
            m.combat.spend_skill('power')
            self.civil_log.append(f"{self._did(m)} 击杀 {self._did(target)} +1SP→ATK")
            self.civil_log = self.civil_log[-4:]

    def _separate(self):
        alive = [m for m in self.monsters if m.combat.alive and m.dying <= 0.0]
        for i, a in enumerate(alive):
            for b in alive[i + 1:]:
                ax, az = a.wrapper.translation[0], a.wrapper.translation[2]
                bx, bz = b.wrapper.translation[0], b.wrapper.translation[2]
                dx, dz = bx - ax, bz - az
                d = math.hypot(dx, dz)
                if d <= 1e-6 or d >= 1.25:
                    continue
                push = (1.25 - d) * 0.5
                ux, uz = dx / d * push, dz / d * push
                a.wrapper.translation = (ax - ux, a.wrapper.translation[1], az - uz)
                b.wrapper.translation = (bx + ux, b.wrapper.translation[1], bz + uz)
                a.wrapper.mark_dirty()
                b.wrapper.mark_dirty()

    def update(self, dt):
        if self.paused:
            return
        self.match_t += dt
        for m in self.monsters:
            m.update(dt)
        for m in self.monsters:
            self._step_monster(m, dt)
        self._separate()
        if self.ffa and hasattr(self, 'terrain_height'):
            for m in self.monsters:
                x = m.wrapper.translation[0]
                z = m.wrapper.translation[2]
                m.wrapper.translation = (x, self.terrain_height(x, z), z)
        self.scene.root.update_world()
        if self.ffa:
            alive = [m for m in self.monsters if m.combat.alive and m.dying <= 0.0]
            if self.winner is None and len(alive) <= 1:
                self.winner = alive[0].id if alive else 'DRAW'
        else:
            a, b = self._alive('A'), self._alive('B')
            if self.winner is None:
                if not a:
                    self.winner = 'B'
                elif not b:
                    self.winner = 'A'

    def on_key(self, symbol, modifiers):
        import pyglet
        key = pyglet.window.key
        if symbol == key.F:
            return None  # 内战模式没有玩家攻击
        if symbol == key.R:
            self.winner = None
            self.match_t = 0.0
            self.civil_log = []
            for m in self.monsters:
                if m.id == 'orc_warchief':
                    m.combat = make_boss()
                    m.wrapper.scale = tuple(v * 1.45 for v in m.base_scale)
                else:
                    m.combat = make_monster(m.id, 1)
                    m.wrapper.scale = m.base_scale
                m.wrapper.translation = getattr(m, 'home', HOME.get(m.id, (0.0, 0.0, 0.0)))
                m.attack_cd = 0.0
                m.dying = 0.0
                m.kills = 0
                m.ai_state = ''
                m.set_visible(True)
                m.reset()
            self._reset_ai_clips()
            self.scene.root.update_world(force=True)
            return None
        return super().on_key(symbol, modifiers)

    def status_text(self):
        state = 'paused' if self.paused else f'{self.fps:.0f}fps'
        last = self.civil_log[-1] if self.civil_log else '准备'
        win = f' WIN={self.winner}' if self.winner else ''
        if self.ffa:
            alive = [m for m in self.monsters if m.combat.alive and m.dying <= 0.0]
            return f'FFA alive {len(alive)}/{len(self.monsters)}  {state}{win} | {last}'
        a, b = self._alive('A'), self._alive('B')
        hp_a = sum(m.combat.hp for m in a)
        hp_b = sum(m.combat.hp for m in b)
        label = '6v1' if self.boss_mode else '3v3'
        return (f'{label} A:{len(a)} HP{hp_a}  B:{len(b)} HP{hp_b}  '
                f'{state}{win} | {last}')


class BossVsSixApp(CivilWarApp):
    TITLE = 'boss vs six · 1v6 auto battle'
    SHOTS = ((4.0, 'docs/monster_boss_vs_six.png'),)


class FreeForAllApp(CivilWarApp):
    TITLE = 'monster free-for-all · 30-way auto battle'
    SHOTS = ((6.0, 'docs/monster_ffa.png'),)

    FILE = {
        'orc_legionary': 'orc_legionary.glb',
        'orc_archer': 'orc_archer.glb',
        'orc_shaman': 'orc_shaman.glb',
        'orc_champion': 'orc_champion.glb',
        'tomb_mummy': 'tomb_mummy.glb',
        'werewolf_captain': 'werewolf_captain.glb',
    }

    def _build_terrain(self):
        import math as _m
        from pyglet.gl import GL_TRIANGLES, glEnable, GL_DEPTH_TEST
        from pyglet.graphics.shader import Shader, ShaderProgram
        from world3d.logic.terrain import (LIGHT_DIR, VERTEX_SRC, emit_row,
                                           height_at, terrain_color)

        self.terrain_seed = 20261125
        self.terrain_scale = 0.28
        n, step = 48, 0.9
        ox = -step * (n - 1) * 0.5
        oz = -step * (n - 1) * 0.5
        hs = [0.0] * (n * n)
        cols = [None] * (n * n)
        for j in range(n):
            for i in range(n):
                x, z = ox + i * step, oz + j * step
                hs[j * n + i] = height_at(x * self.terrain_scale,
                                          z * self.terrain_scale,
                                          self.terrain_seed)
        L = LIGHT_DIR
        for j in range(n):
            jd, ju = max(0, j - 1), min(n - 1, j + 1)
            for i in range(n):
                il, ir = max(0, i - 1), min(n - 1, i + 1)
                h = hs[j * n + i]
                dhdx = (hs[j * n + ir] - hs[j * n + il]) / ((ir - il) * step)
                dhdz = (hs[ju * n + i] - hs[jd * n + i]) / ((ju - jd) * step)
                nx, ny, nz = -dhdx, 1.0, -dhdz
                inv = 1.0 / (_m.sqrt(nx * nx + ny * ny + nz * nz) or 1.0)
                nx, ny, nz = nx * inv, ny * inv, nz * inv
                lam = max(nx * L[0] + ny * L[1] + nz * L[2], 0.0)
                slope = 1.0 - ny
                jit = ((i * 928371 + j * 123457) & 1023) / 1023.0
                cf = terrain_color(max(0.0, h), slope, lam * 0.85, jit)
                cols[j * n + i] = (cf[0] * 0.82, cf[1] * 0.82,
                                   cf[2] * 0.82, 1.0)
        pos, col = [], []
        for j in range(n - 1):
            emit_row(pos, col, hs, cols, n, step, ox, oz, j)
        simple_frag = '''#version 330 core
in vec4 v_col;
out vec4 final_colors;
void main() { final_colors = v_col; }'''
        self.terrain_prog = ShaderProgram(Shader(VERTEX_SRC, 'vertex'),
                                          Shader(simple_frag, 'fragment'))
        self.terrain_mesh = self.terrain_prog.vertex_list(
            len(pos) // 3, GL_TRIANGLES,
            position=('f', pos), colors=('f', col))
        glEnable(GL_DEPTH_TEST)

    def terrain_height(self, x, z):
        from world3d.logic.terrain import height_at
        return height_at(x * self.terrain_scale, z * self.terrain_scale,
                         self.terrain_seed)

    def _draw_terrain(self):
        self.terrain_prog.use()
        self.terrain_mesh.draw(GL_TRIANGLES)

    def render(self):
        aspect = self.window.width / max(1, self.window.height)
        self.renderer.render(self.camera, self.scene, aspect=aspect,
                             window=self.window, pre_post=self._draw_terrain)

    def setup(self):
        super().setup()
        ids = list(self.FILE)
        # 内圈 6 + 外圈 18：同模型独立实例，肉眼可见的密度
        positions = [(math.cos(i * math.tau / 6) * 4.2,
                      math.sin(i * math.tau / 6) * 4.2) for i in range(6)]
        positions += [(math.cos(i * math.tau / 18) * 8.5,
                       math.sin(i * math.tau / 18) * 8.5) for i in range(18)]
        for i, (x, z) in enumerate(positions):
            mid = ids[i % len(ids)]
            m = Monster(mid, self.FILE[mid], 'Idle', (x, 0.0, z),
                        self.env, self.scene.root)
            m.home = (x, 0.0, z)
            m.display_id = f'{mid}#{i}'
            m.team = f'F{i}'
            m.ai_state = ''
            m.attack_cd = 0.0
            m.dying = 0.0
            m.kills = 0
            self.monsters.append(m)
        self._build_terrain()
        self.floor_node.drawable.visible = False
        for m in self.monsters:
            x, _y, z = m.wrapper.translation
            m.wrapper.translation = (x, self.terrain_height(x, z), z)
            m.home = m.wrapper.translation
        self.camera.target = (0.0, 4.0, 0.0)
        self.camera.yaw = 45.0
        self.camera.pitch = 42.0
        self.camera.dist = 30.0
        self.scene.root.update_world(force=True)
        self._reset_ai_clips()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--ffa' in argv:
        os.environ['RIFT_FFA'] = '1'
        argv.remove('--ffa')
        return run(FreeForAllApp, argv)
    if '--boss' in argv:
        os.environ['RIFT_BOSS'] = '1'
        argv.remove('--boss')
        return run(BossVsSixApp, argv)
    return run(CivilWarApp, argv)


if __name__ == '__main__':
    sys.exit(main())
