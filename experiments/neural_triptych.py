# -*- coding: utf-8 -*-
"""P4 neural triptych：超分 / 纹理降噪 / 阴影降噪三条能力同屏对照。

每行三列：参考干净图 / 退化输入 / 神经输出；HUD 打 PSNR 与推理耗时。
权重从 ``--weights-dir``（默认 ``E:/torch_home/world3d``）读，缺失直接报错，
不拿随机初始化网络冒充“神经能力”。

用法::

    PYTHONPATH=D:/projects/repos/3dworld \
      E:/venvs/3dworld-neural/Scripts/python.exe experiments/neural_triptych.py
    ... --smoke 3
    ... --shot
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pyglet
from pyglet.gl import glClearColor
from pyglet.math import Mat4
from pyglet.image import ImageData
from pyglet.sprite import Sprite

from world3d.engine.app import EngineApp, run
from world3d.engine import neural_denoise, neural_shadow, neural_sr
from world3d.engine.proctex import make_marble
from world3d.engine.shaders import get  # noqa: F401  (保持与 demo 依赖一致)

DEFAULT_WEIGHTS = os.environ.get('NEURAL_WEIGHTS_DIR', 'E:/torch_home/world3d')
SIZE = 96
SHADOW_SIZE = 48
SHOTS = ((2.0, 'docs/neural_triptych.png'),)


def _rgba(rgba):
    a = np.frombuffer(rgba, dtype=np.uint8)
    return a.reshape(SIZE, SIZE, 4)


def _psnr_rgba(a, b):
    aa, bb = _rgba(a)[:, :, :3].astype(np.float32) / 255.0, \
        _rgba(b)[:, :, :3].astype(np.float32) / 255.0
    mse = float(((aa - bb) ** 2).mean())
    return 99.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)


def _psnr_arr(a, b):
    mse = float(((a - b) ** 2).mean())
    return 99.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)


def _up_bicubic(rgba, w, h):
    import torch
    import torch.nn.functional as F
    arr = np.frombuffer(rgba, dtype=np.uint8).reshape(h, w, 4).astype(np.float32) / 255.0
    t = torch.from_numpy(arr[:, :, :3].transpose(2, 0, 1).copy()).unsqueeze(0)
    y = F.interpolate(t, scale_factor=2, mode='bicubic', align_corners=False)
    rgb = y.clamp(0, 1).mul(255).round().to(torch.uint8).squeeze(0).permute(1, 2, 0).numpy()
    a = torch.from_numpy(arr[:, :, 3:4].transpose(2, 0, 1).copy()).unsqueeze(0)
    al = F.interpolate(a, scale_factor=2, mode='bilinear', align_corners=False)
    alpha = al.clamp(0, 1).mul(255).round().to(torch.uint8).squeeze(0).permute(1, 2, 0).numpy()
    return np.concatenate([rgb, alpha], axis=2).tobytes()


def _gray_rgba(a):
    g = (np.clip(a, 0, 1) * 255).round().astype(np.uint8)
    return np.stack([g, g, g, np.full_like(g, 255)], axis=2).tobytes()


def _img(rgba):
    n = int(math.isqrt(len(rgba) // 4))
    return ImageData(n, n, 'RGBA', rgba)


class NeuralTriptychApp(EngineApp):
    TITLE = 'neural triptych · SR / texture denoise / shadow denoise'
    HELP = 'ESC quit'
    SHOTS = SHOTS

    def setup(self):
        glClearColor(0.03, 0.04, 0.055, 1.0)
        self.sprites = []
        self.metrics = []
        self._build()

    def _add_cell(self, x, y, w, h, rgba, title, sub=''):
        spr = Sprite(_img(rgba), x=x, y=y)
        spr.scale = min(w / spr.width, h / spr.height)
        self.sprites.append(spr)

    def _build(self):
        wd = os.environ.get('NEURAL_WEIGHTS_DIR', DEFAULT_WEIGHTS)
        paths = {
            'sr': os.path.join(wd, 'neural_sr_marble.pt'),
            'den': os.path.join(wd, 'neural_denoise_marble.pt'),
            'shadow': os.path.join(wd, 'neural_shadow_terrain.pt'),
        }
        missing = [p for p in paths.values() if not os.path.isfile(p)]
        if missing:
            raise SystemExit('[triptych] 缺权重:\n  ' + '\n  '.join(missing)
                             + '\n先跑 scripts/train_neural_*.py，或 --weights-dir 指向正确目录')
        self.status = []

        # ---- 1) SR: 96 HR -> 48 LR -> bicubic/neural 96 ----
        hr = make_marble(size=SIZE, seed=7)['base']
        lr = neural_sr.degrade(hr, scale=2)
        bic = _up_bicubic(lr, SIZE // 2, SIZE // 2)
        sr, sr_st = neural_sr.upscale(lr, width=SIZE // 2, height=SIZE // 2,
                                      scale=2, weights=paths['sr'])
        p_bic, p_sr = _psnr_rgba(bic, hr), _psnr_rgba(sr, hr)
        self.metrics.append(('SR', p_bic, p_sr, sr_st['last_ms'], sr_st['params']))
        self._add_cell(40, 500, 160, 160, hr, 'SR · HR reference')
        self._add_cell(260, 500, 160, 160, bic, 'SR · bicubic ×2',
                       f'PSNR {p_bic:.2f} dB')
        self._add_cell(480, 500, 160, 160, sr, 'SR · neural ×2',
                       f'PSNR {p_sr:.2f} dB  {sr_st["last_ms"]:.1f} ms')

        # ---- 2) texture denoise: clean -> noisy -> neural ----
        clean = hr
        noisy = neural_denoise.add_noise(clean, sigma=25.0, seed=7)
        den, den_st = neural_denoise.denoise(noisy, width=SIZE, height=SIZE,
                                             sigma=25.0, weights=paths['den'])
        p_n, p_d = _psnr_rgba(noisy, clean), _psnr_rgba(den, clean)
        self.metrics.append(('DENOISE', p_n, p_d, den_st['last_ms'], den_st['params']))
        self._add_cell(40, 280, 160, 160, clean, 'Denoise · clean')
        self._add_cell(260, 280, 160, 160, noisy, 'Denoise · noisy σ=25',
                       f'PSNR {p_n:.2f} dB')
        self._add_cell(480, 280, 160, 160, den, 'Denoise · neural',
                       f'PSNR {p_d:.2f} dB  {den_st["last_ms"]:.1f} ms')

        # ---- 3) shadow denoise: clean soft -> noisy hard -> neural ----
        s_clean, s_noisy = neural_shadow.shadow_pair(size=SHADOW_SIZE, seed=7,
                                                     rays=6, steps=28)
        s_den, s_st = neural_shadow.denoise_shadow(s_noisy, weights=paths['shadow'])
        p_sn, p_sd = _psnr_arr(s_noisy, s_clean), _psnr_arr(s_den, s_clean)
        self.metrics.append(('SHADOW', p_sn, p_sd, s_st['last_ms'], s_st['params']))
        self._add_cell(40, 60, 160, 160, _gray_rgba(s_clean), 'Shadow · soft clean')
        self._add_cell(260, 60, 160, 160, _gray_rgba(s_noisy), 'Shadow · 1-ray hard',
                       f'PSNR {p_sn:.2f} dB')
        self._add_cell(480, 60, 160, 160, _gray_rgba(s_den), 'Shadow · neural',
                       f'PSNR {p_sd:.2f} dB  {s_st["last_ms"]:.1f} ms')

    def render(self):
        self.window.clear()
        w, h = self.window.width, self.window.height
        self.window.projection = Mat4.orthogonal_projection(0, w, 0, h, -255, 255)
        self.window.view = Mat4()
        for s in self.sprites:
            s.draw()

    def status_text(self):
        bits = [f'{n}: {a:.1f}->{b:.1f}dB {ms:.0f}ms'
                for n, a, b, ms, _p in self.metrics]
        return ' | '.join(bits)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--weights-dir' in argv:
        i = argv.index('--weights-dir')
        if i + 1 >= len(argv):
            raise SystemExit('--weights-dir needs a directory')
        os.environ['NEURAL_WEIGHTS_DIR'] = os.path.abspath(argv[i + 1])
        del argv[i:i + 2]
    return run(NeuralTriptychApp, argv)


if __name__ == '__main__':
    sys.exit(main())
