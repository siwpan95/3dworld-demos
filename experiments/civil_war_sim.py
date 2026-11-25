# -*- coding: utf-8 -*-
"""headless 内战平衡台：固定 seed 批量跑，对比裸装/装备差距。

用法::

    python experiments/civil_war_sim.py --matches 200
"""
from __future__ import annotations

import argparse

from world3d.logic.civil_war import TEAM_ALL, TEAM_BOSS, batch

A_GEAR = {k: {'sharp': {'damage': 1}}
          for k in ('orc_legionary', 'orc_archer', 'orc_shaman')}
B_GEAR = {k: {'heavy': {'damage': 2}}
          for k in ('orc_champion', 'tomb_mummy', 'werewolf_captain')}

SCENARIOS = (
    ('base', {}),
    ('A +1dmg', {'gear_a': A_GEAR}),
    ('B +2dmg', {'gear_b': B_GEAR}),
    ('both', {'gear_a': A_GEAR, 'gear_b': B_GEAR}),
    ('boss 1v6', {'team_a': TEAM_BOSS, 'team_b': TEAM_ALL}),
)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--matches', type=int, default=200)
    ap.add_argument('--seed', type=int, default=20261125)
    args = ap.parse_args(argv)

    print(f'civil war balance · matches={args.matches} seed0={args.seed}')
    print(f'{"scenario":10} {"A win":>7} {"B win":>7} {"sec":>6} '
          f'{"kill@":>6} {"A HP":>6} {"B HP":>6}')
    for name, kw in SCENARIOS:
        s = batch(matches=args.matches, seed0=args.seed, **kw)
        print(f'{name:10} {s["a_win_rate"]*100:6.1f}% {s["b_win_rate"]*100:6.1f}% '
              f'{s["avg_seconds"]:6.1f} {s["avg_kill_time"]:6.1f} '
              f'{s["avg_a_hp"]:6.1f} {s["avg_b_hp"]:6.1f}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
