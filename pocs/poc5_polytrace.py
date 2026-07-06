"""PoC 5: PolyTrace FX — 輝度バンド輪郭の earcut シャードメッシュ + 人物ゲート。

移植元: ~/Downloads/earcut デモ(Genovese polytrace FX の元ネタ)。
CPU パイプライン: 輝度化 → しきい値バンド → 輪郭+入れ子 → earcut → シャード描画。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt
from cv2.typing import MatLike

ColorBGR = tuple[int, int, int]
Loop = npt.NDArray[np.float32]

LFO_AMPLITUDE = 60.0
THRESHOLD_MIN = 1.0
THRESHOLD_MAX = 254.0

MIN_LOOP_POINTS = 3
HIERARCHY_NO_PARENT = -1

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


def to_luminance(bgr: MatLike) -> npt.NDArray[np.uint8]:
    """BT.601 整数近似 (r*77 + g*150 + b*29) >> 8。デモの toLuminance と同一。"""
    b = bgr[:, :, 0].astype(np.uint32)
    g = bgr[:, :, 1].astype(np.uint32)
    r = bgr[:, :, 2].astype(np.uint32)
    return ((r * 77 + g * 150 + b * 29) >> 8).astype(np.uint8)


@dataclass(frozen=True)
class PolygonWithHoles:
    outer: Loop
    holes: tuple[Loop, ...]


def _simplify_contour(contour: MatLike, tolerance: float) -> Loop | None:
    approx = cv2.approxPolyDP(contour, tolerance, True) if tolerance > 0 else contour
    if len(approx) < MIN_LOOP_POINTS:
        return None
    return approx.reshape(-1, 2).astype(np.float32)


def band_polygons(
    field: npt.NDArray[np.uint8], threshold: float, tolerance: float
) -> list[PolygonWithHoles]:
    """しきい値マスクの輪郭を外周/穴に分類して返す。

    デモの traceContours(marching squares)+ buildPolygons(包含数の偶奇分類)を
    cv2.findContours の RETR_CCOMP(2 レベル階層)で一括代替する。
    """
    mask = (field >= threshold).astype(np.uint8)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    simplified = [_simplify_contour(c, tolerance) for c in contours]
    # hierarchy[0][i] = [next, prev, first_child, parent]
    parents = hierarchy[0][:, 3]
    holes_by_parent: dict[int, list[Loop]] = {}
    for i, loop in enumerate(simplified):
        parent = int(parents[i])
        if parent != HIERARCHY_NO_PARENT and loop is not None:
            holes_by_parent.setdefault(parent, []).append(loop)
    polys: list[PolygonWithHoles] = []
    for i, loop in enumerate(simplified):
        if int(parents[i]) == HIERARCHY_NO_PARENT and loop is not None:
            polys.append(PolygonWithHoles(outer=loop, holes=tuple(holes_by_parent.get(i, []))))
    return polys
