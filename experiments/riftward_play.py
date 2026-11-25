# -*- coding: utf-8 -*-
"""把玩家接回来：WASD 走位、怪物追打、三波 + Boss 的最小可玩闭环。

和 ``monster_spike`` 的区别
--------------------------
- 玩家是场景里的实体（胶囊+头），不是 HUD 里的隐形判定点；
- 怪物不是站桩：追玩家、进范围攻击、玩家会掉血/死亡；
- 三波：W1 兽人小队、W2 亡灵小队、W3 Warchief；
- 玩家机制：F 攻击、K/L 技能点、H 药水、掉落词缀真加成、N 下一波、R 重开。

这是 P5 竖切的可玩版，不追求 10 分钟内容量；先把“玩家真的会被打、真的能成长、
真的能打 Boss”跑通。

用法::

    python experiments/riftward_play.py
    python experiments/riftward_play.py --smoke 3
    python experiments/riftward_play.py --shot
    python experiments/riftward_play.py --wave 3 --shot   # 直接看 Boss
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
from world3d.engine.material import Material  # noqa: E402
from world3d.engine.mesh import Mesh  # noqa: E402
from world3d.engine.scene import Node  # noqa: E402
from world3d.engine.shaders import get  # noqa: E402
from world3d.logic.trpg_combat import (Combatant, LootRoller, make_boss,  # noqa: E402
                                       make_monster, resolve_attack, roll_dice)

MAX_WAVES = 16
BOSS_WAVE = 16
PLAYER_START = (0.0, 0.0, 3.4)
ATTACK_RANGE = 3.0
MONSTER_RANGE = 1.9
AGGRO_RADIUS = 8.5
MOVE_SPEED = 4.8
MONSTER_SPEED = 2.2
ATTACK_CD = 0.75
WINDUP = 0.35

# 8 波计划（同一模型可复用；每波按 wave 缩放 HP/AC/攻击）
WAVE_PLAN = {
    1: ['orc_legionary', 'orc_archer', 'orc_shaman'],
    2: ['orc_champion', 'tomb_mummy', 'werewolf_captain'],
    3: ['orc_legionary', 'orc_champion', 'tomb_mummy'],
    4: ['orc_champion', 'orc_shaman', 'werewolf_captain'],
    5: ['orc_legionary', 'orc_archer', 'tomb_mummy', 'werewolf_captain'],
    6: ['orc_champion', 'orc_shaman', 'tomb_mummy'],
    7: ['orc_legionary', 'orc_archer', 'orc_champion', 'werewolf_captain'],
    8: ['orc_champion', 'orc_shaman', 'tomb_mummy', 'werewolf_captain'],
    9: ['orc_legionary', 'orc_archer', 'orc_champion', 'tomb_mummy',
        'werewolf_captain'],
    10: ['orc_champion', 'orc_shaman', 'tomb_mummy', 'werewolf_captain'],
    11: ['orc_legionary', 'orc_archer', 'orc_champion', 'tomb_mummy',
         'werewolf_captain'],
    12: ['orc_champion', 'orc_shaman', 'tomb_mummy', 'werewolf_captain'],
    13: ['orc_legionary', 'orc_archer', 'orc_champion', 'tomb_mummy',
         'werewolf_captain'],
    14: ['orc_champion', 'orc_shaman', 'tomb_mummy', 'werewolf_captain'],
    15: ['orc_legionary', 'orc_archer', 'orc_champion', 'tomb_mummy',
         'werewolf_captain'],
    16: ['orc_champion'],
}
# 玩家模式的基准值（不直接用 civil war 的调参表）
BASE_STATS = {
    'orc_legionary': (22, 13, 4, '长剑'),
    'orc_archer': (18, 12, 3, '短弓'),
    'orc_shaman': (16, 11, 3, '短剑'),
    'orc_champion': (28, 14, 5, '战斧'),
    'tomb_mummy': (22, 12, 4, '战锤'),
    'werewolf_captain': (24, 13, 4, '匕首'),
}


def wave_positions(n):
    if n == 1:
        return [(0.0, -2.2)]
    if n in (2, 3):
        return [(-3.8, -2.4), (0.0, -3.0), (3.8, -2.4)]
    if n == 4:
        return [(-5.0, -2.4), (-1.7, -3.0), (1.7, -3.0), (5.0, -2.4)]
    return [(-6.0, -2.6), (-3.0, -2.2), (0.0, -3.0), (3.0, -2.2), (6.0, -2.6)]


def wave_stats(mid, wave):
    hp, ac, atk, weapon = BASE_STATS[mid]
    extra = max(0, int(wave) - 1)
    return (int(hp * (1.0 + 0.45 * extra)),
            ac + extra // 3, atk + extra // 3, weapon)


class PlayApp(MonsterSpikeApp):
    TITLE = 'riftward play · WASD + waves + boss'
    HELP = ('WASD move  F attack  K/L skill  H potion  N next wave  '
            'R restart  drag orbit  wheel zoom  ESC quit')
    SHOTS = ((2.5, 'docs/riftward_play.png'),)

    def setup(self):
        super().setup()
        self.player = Combatant('Warden', 220, 17, 8, '长剑')
        self.player_pos = list(PLAYER_START)
        self.player_cd = 0.0
        self.potions = 4
        self.equip_count = 0
        self.wave = 0
        self.state = 'fight'
        self.last = 'WASD 走位，F 攻击'
        self.keys = set()
        self.auto = bool(os.environ.get('PLAY_AUTO'))
        self.auto_t = 0.0
        self.speed = max(1.0, float(os.environ.get('PLAY_SPEED', '1')))
        self.elapsed = 0.0
        self.max_waves = MAX_WAVES
        self.boss_aoe_cd = 0.0
        self.boss_windup = 0.0
        self.active = []
        self.combat_rng = random.Random(20261125)
        self.loot = LootRoller(seed=20261125)
        # 斜 45° 等距俯视：既有纵深，也能同时看到玩家和怪群
        self.camera = OrbitCamera(target=(0.0, 1.0, 1.2), yaw=45.0, pitch=30.0,
                                  dist=14.5, dist_range=(8.0, 30.0),
                                  fov=45.0, far=300.0)
        self._make_player_avatar()
        start = max(1, min(MAX_WAVES, int(os.environ.get('PLAY_WAVE', '1'))))
        self._start_wave(start)
        self.scene.root.update_world(force=True)

    def _make_player_avatar(self):
        """玩家复用怪物 GLB（night_witch），单独实例 + 蓝色染色。"""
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

    def _reset_monster(self, m, name, hp, ac, atk, weapon, pos):
        m.combat = Combatant(name, hp, ac, atk, weapon)
        m.attack_cd = 0.7
        m.dying = 0.0
        m.aggro = False
        m.windup = 0.0
        m.attacking = False
        m.anim_state = ''
        m.wrapper.translation = (pos[0], 0.0, pos[1])
        m.wrapper.scale = m.base_scale
        m.wrapper.mark_dirty()
        m.set_visible(True)
        m.reset()

    def _start_wave(self, wave):
        self.wave = wave
        self.state = 'fight'
        self.last = f'W{wave}/{MAX_WAVES} 开始'
        self.active = []
        self.boss_windup = 0.0
        self.boss_aoe_cd = 2.5 if wave == BOSS_WAVE else 0.0
        for m in self.monsters:
            m.set_visible(False)
        plan = WAVE_PLAN[wave]
        positions = wave_positions(len(plan))
        for i, mid in enumerate(plan):
            m = next(x for x in self.monsters if x.id == mid)
            if wave == BOSS_WAVE:
                name = 'Orc Warchief'
                hp, ac, atk, weapon = 480, 19, 11, '战斧'
            else:
                name = make_monster(mid).name
                hp, ac, atk, weapon = wave_stats(mid, wave)
            pos = (0.0, -5.0) if wave == BOSS_WAVE else positions[i]
            self._reset_monster(m, name, hp, ac, atk, weapon, pos)
            if wave == BOSS_WAVE:
                m.combat = make_boss(480, 19, 11, 1)
                m.wrapper.scale = tuple(v * 1.35 for v in m.base_scale)
                m.set_visible(True)
            self.active.append(m)
        self.player.hp = min(self.player.max_hp, self.player.hp + (40 if wave > 1 else 0))
        self.player_pos = list(PLAYER_START)
        self.player_node.translation = tuple(self.player_pos)
        self.player_avatar.set_visible(True)
        self.player_avatar.animator.set_clip('Idle')
        self.player_moving = False
        self.camera.set_target((0.0, 1.0, 1.2))

    def _nearest_active(self):
        best, bd = None, 1e9
        for m in self.active:
            if not m.combat.alive:
                continue
            dx = m.wrapper.translation[0] - self.player_pos[0]
            dz = m.wrapper.translation[2] - self.player_pos[2]
            d = math.hypot(dx, dz)
            if d < bd:
                best, bd = m, d
        return best, bd

    def _player_attack(self):
        if self.player_cd > 0.0 or self.state != 'fight':
            return
        m, d = self._nearest_active()
        if m is None:
            return
        if d > ATTACK_RANGE:
            self.last = '目标太远，走近再打'
            return
        self.player_cd = ATTACK_CD
        self.player_anim_t = 0.28
        self.player_avatar.animator.set_clip('attack')
        out = resolve_attack(self.player, m.combat, self.combat_rng)
        if out['hit']:
            tag = '暴击' if out['crit'] else '命中'
            self.last = f'{tag} {out["damage"]} → {m.id} HP{out["hp"]}'
        else:
            self.last = f'未命中 {m.id}（d20={out["roll"]}）'
        if not m.combat.alive:
            m.set_visible(False)
            self.player.gain_skill_point(1)
            self.kills = getattr(self, 'kills', 0) + 1
            if self.kills % 2 == 0:
                self.potions = min(5, self.potions + 1)
            drop = self.loot.drop(1)
            if drop:
                item, n, rarity, affixes = drop[0]
                if self.equip_count < 3:
                    self.player.equip(affixes)
                    self.equip_count += 1
                    self.last += f' | EQ {item} [{rarity}] ({self.equip_count}/3)'
                else:
                    self.last += f' | 背包满，{item} 放弃'
            if all(not x.combat.alive for x in self.active):
                if self.wave >= BOSS_WAVE:
                    self.state = 'won'
                    self.last = 'VICTORY · R 重开'
                else:
                    self.state = 'clear'
                    self.auto_t = 0.0
                    self.last = f'W{self.wave} 清空 · N 下一波'
                print(f'[play] W{self.wave} clear · T{self.elapsed:.0f}s HP{self.player.hp} '
                      f'ATK+{self.player.attack_bonus} DMG+{self.player.damage_bonus} '
                      f'SP{self.player.skill_points} POT{self.potions}')

    def _set_monster_state(self, m, state):
        if getattr(m, 'anim_state', '') == state:
            return
        m.anim_state = state
        names = {'idle': ('Idle', 'idle'), 'walk': ('Walk', 'Run', 'walk'),
                 'attack': ('Attack', 'attack'), 'special': ('Special', 'attack')}[state]
        for name in names:
            if m.animator.set_clip(name):
                return

    def _monster_ai(self, m, dt):
        if not m.combat.alive:
            return
        px, pz = self.player_pos[0], self.player_pos[2]
        mx, mz = m.wrapper.translation[0], m.wrapper.translation[2]
        dx, dz = px - mx, pz - mz
        d = math.hypot(dx, dz)
        # 仇恨：进入半径才追；同组怪物一起被拉
        if not getattr(m, 'aggro', False):
            if d <= AGGRO_RADIUS:
                m.aggro = True
                for other in self.active:
                    if other.combat.alive:
                        od = math.hypot(other.wrapper.translation[0] - px,
                                        other.wrapper.translation[2] - pz)
                        if od <= AGGRO_RADIUS:
                            other.aggro = True
            else:
                self._set_monster_state(m, 'idle')
                return
        if d > MONSTER_RANGE:
            m.attacking = False
            m.windup = 0.0
            step = min(MONSTER_SPEED * dt, d - MONSTER_RANGE)
            if d > 1e-9:
                m.wrapper.translation = (mx + dx / d * step,
                                         m.wrapper.translation[1],
                                         mz + dz / d * step)
                m.wrapper.mark_dirty()
            self._set_monster_state(m, 'walk')
            return
        m.attack_cd -= dt
        if m.attacking:
            m.windup -= dt
            if m.windup > 0.0:
                return
            m.attacking = False
            if d > MONSTER_RANGE + 0.35:
                self.last = f'{m.id} 扑空（你拉开了）'
                return
            out = resolve_attack(m.combat, self.player, self.combat_rng)
            if out['hit']:
                self.last = f'{m.id} {out["damage"]}→你 HP{self.player.hp}'
            else:
                self.last = f'{m.id} 未命中你'
            if not self.player.alive:
                self._player_die()
            return
        if m.attack_cd > 0.0:
            self._set_monster_state(m, 'idle')
            return
        m.attacking = True
        m.windup = WINDUP
        m.attack_cd = 1.15
        self._set_monster_state(m, 'attack')

    def _player_die(self):
        self.state = 'dead'
        self.player_avatar.animator.set_clip('Death')
        self.last = '你倒了 · R 重开'
        print(f'[play] DEAD at W{self.wave} T{self.elapsed:.0f}s · HP{self.player.hp}')

    def _boss_aoe(self, dt):
        if self.wave != BOSS_WAVE or self.state != 'fight' or not self.active:
            return
        boss = self.active[0]
        if not boss.combat.alive:
            return
        d = math.hypot(boss.wrapper.translation[0] - self.player_pos[0],
                       boss.wrapper.translation[2] - self.player_pos[2])
        self.boss_aoe_cd -= dt
        if self.boss_windup > 0.0:
            self.boss_windup -= dt
            if self.boss_windup <= 0.0:
                if d <= 7.0:
                    dmg = roll_dice(2, 6, self.combat_rng) + 3
                    self.player.take_damage(dmg)
                    self.last = f'BOSS AOE {dmg}→你 HP{self.player.hp}'
                    print(f'[play] BOSS AOE {dmg} T{self.elapsed:.0f}s HP{self.player.hp}')
                    if not self.player.alive:
                        self._player_die()
                else:
                    self.last = 'BOSS AOE 落空（你跑出去了）'
                self.boss_aoe_cd = 6.0
            return
        if self.boss_aoe_cd <= 0.0 and d <= 7.0:
            self.boss_windup = 1.0
            self.boss_aoe_cd = 6.0
            self._set_monster_state(boss, 'special')
            self.last = 'BOSS AOE 蓄力 1.0s · 快跑'

    def _separate(self):
        alive = [m for m in self.active if m.combat.alive]
        for i, a in enumerate(alive):
            for b in alive[i + 1:]:
                ax, az = a.wrapper.translation[0], a.wrapper.translation[2]
                bx, bz = b.wrapper.translation[0], b.wrapper.translation[2]
                dx, dz = bx - ax, bz - az
                d = math.hypot(dx, dz)
                if 1e-9 < d < 1.2:
                    push = (1.2 - d) * 0.5
                    ux, uz = dx / d * push, dz / d * push
                    a.wrapper.translation = (ax - ux, a.wrapper.translation[1], az - uz)
                    b.wrapper.translation = (bx + ux, b.wrapper.translation[1], bz + uz)
                    a.wrapper.mark_dirty()
                    b.wrapper.mark_dirty()

    def update(self, dt):
        if self.paused:
            return
        dt = dt * self.speed
        self.elapsed += dt
        self.player_cd = max(0.0, self.player_cd - dt)
        if self.state == 'clear':
            self.auto_t += dt
            if self.auto and self.auto_t > 1.2 and self.wave < MAX_WAVES:
                self.auto_t = 0.0
                self._start_wave(self.wave + 1)
        if self.state == 'fight':
            if self.auto:
                self.auto_t += dt
                m, d = self._nearest_active()
                if self.player.hp < 45 and self.potions > 0:
                    self.potions -= 1
                    self.player.hp = min(self.player.max_hp, self.player.hp + 30)
                    self.last = f'自动喝药 +30（剩 {self.potions}）'
                if self.player.skill_points > 0:
                    self.player.spend_skill('power')
                if m is not None and d > 2.45:
                    dx = m.wrapper.translation[0] - self.player_pos[0]
                    dz = m.wrapper.translation[2] - self.player_pos[2]
                    ln = math.hypot(dx, dz) or 1.0
                    nx = self.player_pos[0] + dx / ln * MOVE_SPEED * dt
                    nz = self.player_pos[2] + dz / ln * MOVE_SPEED * dt
                    self.player_pos = [max(-9.5, min(9.5, nx)), 0.0,
                                       max(-5.5, min(5.5, nz))]
                    self.player_node.translation = tuple(self.player_pos)
                elif self.player_cd <= 0.0:
                    self._player_attack()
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
            mx = f * -fx + r * fz
            mz = f * -fz + r * -fx
            ln = math.hypot(mx, mz)
            if ln > 1e-6:
                mx, mz = mx / ln * MOVE_SPEED * dt, mz / ln * MOVE_SPEED * dt
                x = max(-9.5, min(9.5, self.player_pos[0] + mx))
                z = max(-5.5, min(5.5, self.player_pos[2] + mz))
                self.player_pos = [x, 0.0, z]
                self.player_node.translation = tuple(self.player_pos)
                if self.player_anim_t <= 0.0 and not self.player_moving:
                    self.player_avatar.animator.set_clip('Walk')
                    self.player_moving = True
            for m in self.active:
                self._monster_ai(m, dt)
            self._boss_aoe(dt)
            self._separate()
            k = 1.0 - math.exp(-10.0 * dt)
            look_z = self.player_pos[2] - 2.2
            tx = self.camera.target[0] + (self.player_pos[0] - self.camera.target[0]) * k
            tz = self.camera.target[2] + (look_z - self.camera.target[2]) * k
            self.camera.set_target((tx, 1.0, tz))
        for m in self.monsters:
            m.update(dt)
        self.scene.root.update_world()
    def on_key(self, symbol, modifiers):
        key = pyglet.window.key
        if symbol in (key.W, key.A, key.S, key.D, key.UP, key.DOWN, key.LEFT, key.RIGHT):
            self.keys.add(symbol)
            return None
        if symbol == key.F:
            self._player_attack()
            return None
        if symbol == key.K and self.player.spend_skill('power'):
            self.last = '技能点 → 攻击 +1'
            return None
        if symbol == key.L and self.player.spend_skill('precision'):
            self.last = '技能点 → 伤害 +1'
            return None
        if symbol == key.H and self.potions > 0 and self.player.alive:
            self.potions -= 1
            self.player.hp = min(self.player.max_hp, self.player.hp + 30)
            self.last = f'喝药 +30 HP（剩 {self.potions}）'
            return None
        if symbol == key.N and self.state == 'clear':
            self._start_wave(min(MAX_WAVES, self.wave + 1))
            return None
        if symbol == key.R:
            self.player = Combatant('Warden', 220, 17, 8, '长剑')
            self.player_avatar.combat = self.player
            self.potions = 4
            self.equip_count = 0
            self.state = 'fight'
            self.elapsed = 0.0
            self.boss_aoe_cd = 0.0
            self.boss_windup = 0.0
            self._start_wave(1)
            return None
        return super().on_key(symbol, modifiers)

    def on_key_release(self, symbol, modifiers):
        self.keys.discard(symbol)
        return None

    def status_text(self):
        state = 'paused' if self.paused else f'{self.fps:.0f}fps'
        boss = ' BOSS' if self.wave == 3 else ''
        return (f'W{self.wave}/{MAX_WAVES}{boss} T{self.elapsed:.0f}s '
                f'HP{self.player.hp}/{self.player.max_hp} '
                f'AC{self.player.ac} ATK+{self.player.attack_bonus} '
                f'DMG+{self.player.damage_bonus} SP{self.player.skill_points} '
                f'POT{self.potions} {state} | {self.last}')


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--auto' in argv:
        os.environ['PLAY_AUTO'] = '1'
        argv.remove('--auto')
        PlayApp.SHOTS = ((180.0, 'docs/riftward_play_auto.png'),)
    if '--speed' in argv:
        i = argv.index('--speed')
        if i + 1 >= len(argv):
            raise SystemExit('--speed needs a number')
        os.environ['PLAY_SPEED'] = argv[i + 1]
        del argv[i:i + 2]
    if '--wave' in argv:
        i = argv.index('--wave')
        if i + 1 >= len(argv):
            raise SystemExit('--wave needs 1..3')
        os.environ['PLAY_WAVE'] = argv[i + 1]
        del argv[i:i + 2]
    return run(PlayApp, argv)


if __name__ == '__main__':
    sys.exit(main())
