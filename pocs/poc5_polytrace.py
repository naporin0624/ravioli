"""PoC 5: PolyTrace FX — 輝度バンド輪郭の earcut シャードメッシュ + 人物ゲート。

移植元: ~/Downloads/earcut デモ(Genovese polytrace FX の元ネタ)。
CPU パイプライン: 輝度化 → しきい値バンド → 輪郭+入れ子 → earcut → シャード描画。
"""

from __future__ import annotations

import math

ColorBGR = tuple[int, int, int]

LFO_AMPLITUDE = 60.0
THRESHOLD_MIN = 1.0
THRESHOLD_MAX = 254.0

# デモ WGSL PALETTE(RGB float)を BGR uint8 へ変換した 8 色
PALETTE_BGR: tuple[ColorBGR, ...] = (
    (31, 13, 5),
    (115, 46, 13),
    (217, 115, 13),
    (217, 191, 26),
    (166, 242, 89),
    (77, 242, 217),
    (38, 191, 255),
    (217, 242, 255),
)

FILL_BRIGHTNESS_BASE = 0.75
FILL_BRIGHTNESS_SPAN = 0.25
VIDEO_BRIGHTNESS_BASE = 0.7
VIDEO_BRIGHTNESS_SPAN = 0.3


def compute_thresholds(
    bands: int, spread: float, lfo_rate: float, lfo_depth: float, time_sec: float
) -> tuple[float, ...]:
    lfo = lfo_depth * LFO_AMPLITUDE * math.sin(2.0 * math.pi * lfo_rate * time_sec)
    thresholds: list[float] = []
    for i in range(bands):
        base = 255.0 * (i + 1) / (bands + 1)
        value = 128.0 + (base - 128.0) * spread + lfo
        thresholds.append(min(THRESHOLD_MAX, max(THRESHOLD_MIN, value)))
    return tuple(thresholds)


def seed_of(i: int) -> float:
    s = math.sin(i * 127.1 + 311.7) * 43758.5453
    return s - math.floor(s)


def _scale_color(color: ColorBGR, factor: float) -> ColorBGR:
    b, g, r = color
    return (int(b * factor), int(g * factor), int(r * factor))


def fill_color(band: int, seed: float) -> ColorBGR:
    base = PALETTE_BGR[band % len(PALETTE_BGR)]
    return _scale_color(base, FILL_BRIGHTNESS_BASE + FILL_BRIGHTNESS_SPAN * seed)


def video_color(sample_bgr: ColorBGR, seed: float) -> ColorBGR:
    return _scale_color(sample_bgr, VIDEO_BRIGHTNESS_BASE + VIDEO_BRIGHTNESS_SPAN * seed)
