"""PoC 5: PolyTrace FX — 輝度バンド輪郭の earcut シャードメッシュ + 人物ゲート。

移植元: ~/Downloads/earcut デモ(Genovese polytrace FX の元ネタ)。
CPU パイプライン: 輝度化 → しきい値バンド → 輪郭+入れ子 → earcut → シャード描画。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import assert_never

import cv2
import mapbox_earcut
import numpy as np
import numpy.typing as npt
import torch
from cv2.typing import MatLike
from ultralytics import YOLO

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


FLOATS_PER_VERTEX = 6


def triangulate_band(
    polys: list[PolygonWithHoles],
    band: int,
    inv_w: float,
    inv_h: float,
    seed_base: int,
) -> tuple[npt.NDArray[np.float32], int]:
    """ポリゴン群を earcut し、[x, y, cx, cy, seed, band] × 頂点の soup を返す。"""
    chunks: list[npt.NDArray[np.float32]] = []
    tri_counter = seed_base
    for poly in polys:
        rings = [poly.outer, *poly.holes]
        verts = np.concatenate(rings)
        ring_ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
        indices = mapbox_earcut.triangulate_float32(verts, ring_ends)
        if len(indices) == 0:
            continue
        tri = verts[indices].reshape(-1, 3, 2)  # (T, 3, 2) 働き解像度 px
        tri_count = len(tri)
        centroids = tri.mean(axis=1)  # (T, 2)
        seeds = np.array([seed_of(tri_counter + t) for t in range(tri_count)], dtype=np.float32)
        tri_counter += tri_count
        scale = np.array([inv_w, inv_h], dtype=np.float32)
        chunk = np.empty((tri_count, 3, FLOATS_PER_VERTEX), dtype=np.float32)
        chunk[:, :, 0:2] = tri * scale
        chunk[:, :, 2:4] = (centroids * scale)[:, np.newaxis, :]
        chunk[:, :, 4] = seeds[:, np.newaxis]
        chunk[:, :, 5] = float(band)
        chunks.append(chunk.reshape(-1, FLOATS_PER_VERTEX))
    if not chunks:
        return np.empty((0, FLOATS_PER_VERTEX), dtype=np.float32), tri_counter - seed_base
    return np.concatenate(chunks), tri_counter - seed_base


def build_soup(
    field: npt.NDArray[np.uint8], thresholds: tuple[float, ...], tolerance: float
) -> npt.NDArray[np.float32]:
    height, width = field.shape
    inv_w = 1.0 / width
    inv_h = 1.0 / height
    chunks: list[npt.NDArray[np.float32]] = []
    seed_base = 0
    for band, threshold in enumerate(thresholds):
        polys = band_polygons(field, threshold, tolerance)
        soup, tri_count = triangulate_band(polys, band, inv_w, inv_h, seed_base)
        seed_base += tri_count
        if soup.size > 0:
            chunks.append(soup)
    if not chunks:
        return np.empty((0, FLOATS_PER_VERTEX), dtype=np.float32)
    return np.concatenate(chunks)


def apply_shatter(
    soup: npt.NDArray[np.float32],
    time_sec: float,
    explode: float,
    rotate: float,
    jitter: float,
) -> npt.NDArray[np.float32]:
    """デモ WGSL vs のシャード変形の CPU 移植。soup は破壊しない。"""
    if soup.size == 0 or (explode == 0.0 and rotate == 0.0 and jitter == 0.0):
        return soup
    out = soup.copy()
    seed = soup[:, 4]
    angle = (
        rotate * time_sec * (seed - 0.5) * 4.0
        + jitter * np.sin(time_sec * (1.0 + seed * 5.0)) * 0.5
    )
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    rel_x = soup[:, 0] - soup[:, 2]
    rel_y = soup[:, 1] - soup[:, 3]
    spread = explode * (0.2 + 0.8 * seed)
    out[:, 0] = soup[:, 2] + rel_x * cos_a - rel_y * sin_a + np.cos(seed * 2.0 * np.pi) * spread
    out[:, 1] = soup[:, 3] + rel_x * sin_a + rel_y * cos_a + np.sin(seed * 2.0 * np.pi) * spread
    return out


class Mode(StrEnum):
    FILL = "fill"
    WIRE = "wire"
    VIDEO = "video"


WIRE_THICKNESS_PX = 1


def _triangle_color(
    mode: Mode, band: int, seed: float, centroid_px: tuple[int, int], source_bgr: MatLike
) -> ColorBGR:
    match mode:
        case Mode.FILL | Mode.WIRE:
            return fill_color(band, seed)
        case Mode.VIDEO:
            cx, cy = centroid_px
            b, g, r = source_bgr[cy, cx]
            return video_color((int(b), int(g), int(r)), seed)
        case _ as unreachable:
            assert_never(unreachable)


def render_soup(
    canvas: MatLike,
    soup: npt.NDArray[np.float32],
    mode: Mode,
    source_bgr: MatLike,
) -> None:
    if soup.size == 0:
        return
    height, width = canvas.shape[:2]
    tris = soup.reshape(-1, 3, FLOATS_PER_VERTEX)
    scale = np.array([width, height], dtype=np.float32)
    points = (tris[:, :, 0:2] * scale).astype(np.int32)  # (T, 3, 2) 出力解像度 px
    centroids = np.clip(
        (tris[:, 0, 2:4] * scale).astype(np.int32),
        0,
        np.array([width - 1, height - 1]),
    )
    for t in range(len(tris)):
        band = int(tris[t, 0, 5])
        seed = float(tris[t, 0, 4])
        centroid_px = (int(centroids[t, 0]), int(centroids[t, 1]))
        color = _triangle_color(mode, band, seed, centroid_px, source_bgr)
        match mode:
            case Mode.WIRE:
                cv2.polylines(canvas, [points[t]], True, color, WIRE_THICKNESS_PX, cv2.LINE_AA)
            case Mode.FILL | Mode.VIDEO:
                cv2.fillPoly(canvas, [points[t]], color, cv2.LINE_AA)
            case _ as unreachable:
                assert_never(unreachable)


PERSON_CLASS_ID = 0
MASK_BINARY_THRESHOLD = 0.5
SEG_MODEL_PATH = "yolo11n-seg.pt"


def combine_person_masks(
    masks: npt.NDArray[np.float32], out_size: tuple[int, int]
) -> npt.NDArray[np.uint8]:
    """インスタンスマスク群の和集合を 0/255 の uint8 で out_size=(w, h) に返す。"""
    width, height = out_size
    if masks.shape[0] == 0:
        return np.zeros((height, width), dtype=np.uint8)
    union = (masks.max(axis=0) >= MASK_BINARY_THRESHOLD).astype(np.uint8) * 255
    resized = cv2.resize(union, (width, height), interpolation=cv2.INTER_NEAREST)
    return resized.astype(np.uint8)


def gate_field(
    field: npt.NDArray[np.uint8], person_mask: npt.NDArray[np.uint8]
) -> npt.NDArray[np.uint8]:
    """輝度フィールドを人物マスクでゲートする(人物外 = 0 → バンド輪郭が体内だけを走る)。"""
    gated: npt.NDArray[np.uint8] = np.where(person_mask > 0, field, np.uint8(0))
    return gated


class PersonSegmenter:
    """yolo11n-seg の person セグメンテーション。初回 predict でモデルを自動 DL する。"""

    def __init__(self, model_path: str = SEG_MODEL_PATH) -> None:
        self._model = YOLO(model_path)

    def person_mask(self, frame_bgr: MatLike, out_size: tuple[int, int]) -> npt.NDArray[np.uint8]:
        result = self._model.predict(frame_bgr, classes=[PERSON_CLASS_ID], verbose=False)[0]
        if result.masks is None:
            width, height = out_size
            return np.zeros((height, width), dtype=np.uint8)
        raw = result.masks.data
        raw_np = raw.cpu().numpy() if isinstance(raw, torch.Tensor) else raw
        masks = raw_np.astype(np.float32)
        return combine_person_masks(masks, out_size)
