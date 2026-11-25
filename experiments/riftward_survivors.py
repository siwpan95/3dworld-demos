# -*- coding: utf-8 -*-
"""Riftward Survivors：吸血鬼幸存者式 10 分钟竖切。

和 ``riftward_play`` 的区别
--------------------------
- 玩家只负责 WASD 走位，攻击**自动**索敌（F 只是手动补一刀）；
- 不按波次清场，而是按时间持续刷怪，怪从玩家周围 7~10m 外进场；
- 击杀给 XP，升级暂停并三选一：攻击 / 攻速 / 生命；
- 10:00 刷 Boss，Boss 有 AOE；击杀 Boss 即胜利；
- 不再走暗黑式装备栏，旧装备系统留在 ``riftward_play``。

这是玩法转向的 spike，不是最终美术/音效/内容量。

用法::

    python experiments/riftward_survivors.py
    python experiments/riftward_survivors.py --smoke 10
    python experiments/riftward_survivors.py --shot
    python experiments/riftward_survivors.py --auto --speed 8 --smoke 90
"""
from __future__ import annotations

import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pyglet  # noqa: E402
from monster_spike import Monster, MonsterSpikeApp  # noqa: E402

from world3d.engine.app import run  # noqa: E402
from world3d.engine.camera import OrbitCamera  # noqa: E402
from world3d.logic.trpg_combat import (Combatant, make_boss, make_monster,  # noqa: E402
                                       resolve_attack, roll_dice)

TIME_LIMIT = 600.0
PLAYER_START = (0.0, 0.0, 3.4)
ENEMY_BASE = {
    'orc_legionary': (18, 13, 4, '长剑'),
    'orc_archer': (15, 12, 3, '短弓'),
    'orc_shaman': (14, 11, 3, '短剑'),
    'orc_champion': (26, 14, 5, '战斧'),
    'tomb_mummy': (20, 12, 4, '战锤'),
    'werewolf_captain': (19, 13, 4, '匕首'),
}
UPGRADES = (
    ('power', '攻击 +1'),
    ('haste', '攻速 +12%'),
    ('vitality', '生命上限 +20 / 回满'),
)


class SurvivorsApp(MonsterSpikeApp):
    TITLE = 'riftward survivors · 10:00 / auto-fire / xp'
    HELP = 'WASD 走位  F 补刀  1/2/3 升级  R 重开  drag orbit  ESC'
    SHOTS = ((5.0, 'docs/riftward_survivors.png'),)

    def setup(self):
        super().setup()
        self.player = Combatant('Warden', 300, 15, 9, '长剑')
        self.player_pos = list(PLAYER_START)
        self.player_cd = 0.0
        self.atk_interval = 0.40
        self.xp = 0
        self.xp_next = 8
        self.level = 1
        self.kills = 0
        self.elapsed = 0.0
        self.state = 'fight'
        self.pending_levels = 0
        self.choices = []
        self.last = 'WASD 走位，攻击自动'
        self.keys = set()
        self.auto = bool(os.environ.get('PLAY_AUTO'))
        self.speed = max(1.0, float(os.environ.get('PLAY_SPEED', '1')))
        self.rng = random.Random(20261125)
        self.enemies = []
        self.spawn_t = 0.0
        self.boss = None
        self.boss_aoe_cd = 0.0
        self.boss_windup = 0.0
        self.pool = list(self.monsters)
        for m in self.pool:
            m.set_visible(False)
        self._make_player()
        # 幸存者用俯视角：高 pitch，45° yaw 保留一点体积感
        self.camera = OrbitCamera(target=(0.0, 1.0, 3.4), yaw=45.0, pitch=65.0,
                                  dist=13.0, dist_range=(8.0, 26.0),
                                  fov=55.0, far=300.0)
        # 开局给三只，别让玩家站着等
        for _ in range(3):
            self._spawn_enemy()
        self.scene.root.update_world(force=True)

    def _make_player(self):
        self.player_avatar = Monster('night_witch', 'night_witch.glb', 'Idle',
                                     self.player_pos, self.env, self.scene.root)
        self.player_avatar.id = 'player'
        self.player_avatar.combat = self.player
        for msh in self.player_avatar.meshes:
            msh.material.base_color = (0.38, 0.66, 1.0)
            msh.material.emissive = (0.02, 0.06, 0.16)
        self.player_node = self.player_avatar.wrapper
        self.player_node.translation = tuple(self.player_pos)
        self.player_anim_t = 0.0
        self.player_moving = False

    def _reset(self):
        self.player = Combatant('Warden', 300, 15, 9, '长剑')
        self.player_avatar.combat = self.player
        self.player_pos = list(PLAYER_START)
        self.player_node.translation = tuple(self.player_pos)
        self.player_avatar.set_visible(True)
        self.player_avatar.animator.set_clip('Idle')
        self.player_cd = 0.0
        self.atk_interval = 0.40
        self.xp = 0
        self.xp_next = 8
        self.level = 1
        self.kills = 0
        self.elapsed = 0.0
        self.state = 'fight'
        self.pending_levels = 0
        self.choices = []
        self.last = 'WASD 走位，攻击自动'
        self.enemies = []
        self.boss = None
        self.boss_aoe_cd = 0.0
        self.boss_windup = 0.0
        self.spawn_t = 0.0
        for m in self.pool:
            m.set_visible(False)
        for _ in range(3):
            self._spawn_enemy()
        self.camera.set_target((0.0, 1.0, 3.4))
        self.scene.root.update_world(force=True)

    def _spawn_point(self):
        a = self.rng.uniform(0.0, math.tau)
        d = self.rng.uniform(7.0, 10.0)
        return (max(-10.0, min(10.0, self.player_pos[0] + math.cos(a) * d)),
                max(-7.0, min(7.0, self.player_pos[2] + math.sin(a) * d)))

    def _spawn_enemy(self, boss=False):
        idle = [m for m in self.pool if m not in self.enemies and m is not self.boss]
        if not idle:
            return None
        m = self.rng.choice(idle)
        mid = m.id
        tier = 1.0 + self.elapsed / 150.0
        if boss:
            m.combat = make_boss(600, 19, 11, 1)
            m.wrapper.scale = tuple(v * 1.35 for v in m.base_scale)
            m.wrapper.translation = (0.0, 0.0, -5.0)
        else:
            hp, ac, atk, weapon = ENEMY_BASE[mid]
            m.combat = Combatant(make_monster(mid).name, int(hp * tier),
                                 ac + int(self.elapsed // 180),
                                 atk + int(self.elapsed // 240), weapon)
            m.wrapper.scale = m.base_scale
            x, z = self._spawn_point()
            m.wrapper.translation = (x, 0.0, z)
        m.wrapper.mark_dirty()
        m.set_visible(True)
        m.reset()
        m.aggro = True
        m.windup = 0.0
        m.attacking = False
        m.attack_cd = 0.4
        m.anim_state = ''
        m.dying = 0.0
        self.enemies.append(m)
        return m

    def _nearest(self):
        best, bd = None, 1e9
        for m in self.enemies:
            if not m.combat.alive:
                continue
            d = math.hypot(m.wrapper.translation[0] - self.player_pos[0],
                           m.wrapper.translation[2] - self.player_pos[2])
            if d < bd:
                best, bd = m, d
        return best, bd

    def _fire(self):
        if self.player_cd > 0.0 or self.state not in ('fight', 'boss'):
            return
        target, d = self._nearest()
        if target is None or d > 5.0:
            return
        self.player_cd = self.atk_interval
        self.player_anim_t = 0.22
        self.player_avatar.animator.set_clip('Attack')
        out = resolve_attack(self.player, target.combat, self.rng)
        if out['hit']:
            self.last = f'你 {out["damage"]}→{target.id} HP{out["hp"]}'
        if not target.combat.alive:
            self.kills += 1
            self.xp += 4
            target.set_visible(False)
            self.enemies.remove(target)
            self.last = f'击杀 {target.id} +4XP'
            if self.xp >= self.xp_next:
                self.pending_levels += 1
                self.xp -= self.xp_next
                self.xp_next = int(self.xp_next * 1.35 + 4)
                self._begin_levelup()

    def _begin_levelup(self):
        if self.state not in ('fight', 'boss'):
            return
        self.state = 'levelup'
        self.choices = list(UPGRADES)
        self.rng.shuffle(self.choices)
        self.last = '升级！1/2/3 选一个'
        print(f'[surv] LEVELUP LV{self.level} T{self.elapsed:.0f}s choices={[c[0] for c in self.choices]}')
        if self.auto:
            if self.player.hp < self.player.max_hp * 0.55:
                idx = next((i for i, (k, _l) in enumerate(self.choices) if k == 'vitality'), 0)
            else:
                idx = next((i for i, (k, _l) in enumerate(self.choices) if k in ('power', 'haste')), 0)
            self._choose(idx)

    def _choose(self, i):
        if self.state != 'levelup' or not (0 <= i < len(self.choices)):
            return
        key, label = self.choices[i]
        if key == 'power':
            self.player.attack_bonus += 1
        elif key == 'haste':
            self.atk_interval = max(0.18, self.atk_interval * 0.88)
        elif key == 'vitality':
            self.player.max_hp += 20
            self.player.hp = self.player.max_hp
        self.level += 1
        print(f'[surv] PICK {key} -> LV{self.level} T{self.elapsed:.0f}s')
        self.state = 'boss' if self.boss is not None and self.boss.combat.alive else 'fight'
        self.pending_levels = max(0, self.pending_levels - 1)
        if self.pending_levels > 0:
            self._begin_levelup()
        else:
            self.last = f'LV{self.level} {label}'

    def _monster_ai(self, m, dt):
        if not m.combat.alive:
            return
        px, pz = self.player_pos[0], self.player_pos[2]
        mx, mz = m.wrapper.translation[0], m.wrapper.translation[2]
        dx, dz = px - mx, pz - mz
        d = math.hypot(dx, dz)
        if d > 1.9:
            step = min(2.2 * dt, d - 1.9)
            if d > 1e-9:
                m.wrapper.translation = (mx + dx / d * step,
                                         m.wrapper.translation[1],
                                         mz + dz / d * step)
                m.wrapper.mark_dirty()
            return
        m.attack_cd -= dt
        if m.attacking:
            m.windup -= dt
            if m.windup > 0:
                return
            m.attacking = False
            if d > 2.25:
                return
            out = resolve_attack(m.combat, self.player, self.rng)
            if out['hit']:
                self.last = f'{m.id} {out["damage"]}→你 HP{self.player.hp}'
            if not self.player.alive:
                self.state = 'dead'
                self.player_avatar.animator.set_clip('Death')
                self.last = '你倒了 · R 重开'
                print(f'[surv] DEAD T{self.elapsed:.0f}s K{self.kills} LV{self.level}')
            return
        if m.attack_cd <= 0:
            m.attacking = True
            m.windup = 0.35
            m.attack_cd = 1.15

    def _boss_aoe(self, dt):
        if self.boss is None or not self.boss.combat.alive:
            return
        boss = self.boss
        d = math.hypot(boss.wrapper.translation[0] - self.player_pos[0],
                       boss.wrapper.translation[2] - self.player_pos[2])
        self.boss_aoe_cd -= dt
        if self.boss_windup > 0:
            self.boss_windup -= dt
            if self.boss_windup <= 0:
                if d <= 7.0:
                    dmg = roll_dice(2, 6, self.rng) + 3
                    self.player.take_damage(dmg)
                    self.last = f'BOSS AOE {dmg}→你 HP{self.player.hp}'
                    if not self.player.alive:
                        self.state = 'dead'
                        self.player_avatar.animator.set_clip('Death')
                else:
                    self.last = 'BOSS AOE 落空（你跑出去了）'
                self.boss_aoe_cd = 6.0
            return
        if self.boss_aoe_cd <= 0 and d <= 7.0:
            self.boss_windup = 1.0
            self.boss_aoe_cd = 6.0
            self.boss.animator.set_clip('Special')
            self.last = 'BOSS AOE 蓄力 1.0s · 快跑'

    def _move_player(self, dt):
        f = r = 0.0
        key = pyglet.window.key
        if key.W in self.keys or key.UP in self.keys:
            f += 1
        if key.S in self.keys or key.DOWN in self.keys:
            f -= 1
        if key.D in self.keys or key.RIGHT in self.keys:
            r += 1
        if key.A in self.keys or key.LEFT in self.keys:
            r -= 1
        if self.auto:
            target, d = self._nearest()
            if target is not None and d < 4.2:
                f, r = -1.0, 0.0
            elif target is not None:
                f = 1.0
        if f == 0 and r == 0:
            return
        yaw = math.radians(self.camera.yaw)
        fx, fz = math.sin(yaw), math.cos(yaw)
        mx = f * -fx + r * fz
        mz = f * -fz + r * -fx
        ln = math.hypot(mx, mz) or 1.0
        speed = 4.8 * dt
        x = max(-10.0, min(10.0, self.player_pos[0] + mx / ln * speed))
        z = max(-7.0, min(7.0, self.player_pos[2] + mz / ln * speed))
        self.player_pos = [x, 0.0, z]
        self.player_node.translation = tuple(self.player_pos)

    def update(self, dt):
        if self.paused:
            return
        dt *= self.speed
        if self.state == 'levelup':
            return
        if self.state in ('won', 'dead'):
            self.player_avatar.update(dt)
            self.scene.root.update_world()
            return
        self.elapsed += dt
        self.player_cd = max(0.0, self.player_cd - dt)
        if self.elapsed >= TIME_LIMIT and self.boss is None:
            self.boss = self._spawn_enemy(boss=True)
            self.state = 'boss'
            self.last = '10:00 · BOSS 出现'
            print(f'[surv] BOSS spawn T{self.elapsed:.0f}s HP{self.boss.combat.hp}')
        if self.boss is None:
            self.spawn_t += dt
            if self.spawn_t >= max(0.55, 1.5 - self.elapsed / 500) and len(self.enemies) < 5:
                self.spawn_t = 0.0
                self._spawn_enemy()
        self._move_player(dt)
        k = 1.0 - math.exp(-8.0 * dt)
        tx = self.camera.target[0] + (self.player_pos[0] - self.camera.target[0]) * k
        tz = self.camera.target[2] + (self.player_pos[2] - self.camera.target[2]) * k
        self.camera.set_target((tx, 1.0, tz))
        self._fire()
        for m in list(self.enemies):
            self._monster_ai(m, dt)
        self._boss_aoe(dt)
        self.player_avatar.update(dt)
        if self.player_anim_t > 0:
            self.player_anim_t = max(0.0, self.player_anim_t - dt)
            if self.player_anim_t == 0:
                self.player_avatar.animator.set_clip('Idle')
        for m in self.pool:
            m.update(dt)
        self.scene.root.update_world()
        if self.boss is not None and not self.boss.combat.alive and self.state != 'won':
            self.state = 'won'
            self.last = 'BOSS 倒下 · VICTORY · R 重开'
            print(f'[surv] WIN T{self.elapsed:.0f}s K{self.kills} LV{self.level}')

    def on_key(self, symbol, modifiers):
        key = pyglet.window.key
        if symbol in (key.W, key.A, key.S, key.D, key.UP, key.DOWN, key.LEFT, key.RIGHT):
            self.keys.add(symbol)
            return None
        if self.state == 'levelup' and symbol in (key._1, key._2, key._3):
            self._choose(symbol - key._1)
            return None
        if symbol == key.F:
            self._fire()
            return None
        if symbol == key.R:
            self._reset()
            return None
        return super().on_key(symbol, modifiers)

    def on_key_release(self, symbol, modifiers):
        self.keys.discard(symbol)
        return None

    def status_text(self):
        remain = max(0, int(TIME_LIMIT - self.elapsed))
        mm, ss = divmod(remain, 60)
        boss = ''
        if self.boss is not None and self.boss.combat.alive:
            boss = f' BOSS {self.boss.combat.hp}/{self.boss.combat.max_hp}'
        if self.state == 'levelup':
            opts = '  '.join(f'{i+1}:{lab}' for i, (_k, lab) in enumerate(self.choices))
            return f'LV{self.level} 升级！ {opts}'
        state = 'paused' if self.paused else f'{self.fps:.0f}fps'
        return (f'{mm:02d}:{ss:02d}  LV{self.level} XP{self.xp}/{self.xp_next}  '
                f'HP{self.player.hp}/{self.player.max_hp} K{self.kills}{boss}  '
                f'{state} | {self.last}')


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--auto' in argv:
        os.environ['PLAY_AUTO'] = '1'
        argv.remove('--auto')
        SurvivorsApp.SHOTS = ((120.0, 'docs/riftward_survivors_auto.png'),)
    if '--speed' in argv:
        i = argv.index('--speed')
        if i + 1 >= len(argv):
            raise SystemExit('--speed needs a number')
        os.environ['PLAY_SPEED'] = argv[i + 1]
        del argv[i:i + 2]
    return run(SurvivorsApp, argv)


if __name__ == '__main__':
    sys.exit(main())
