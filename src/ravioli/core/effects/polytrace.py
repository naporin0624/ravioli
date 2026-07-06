"""PolyTrace effect — 輝度バンド輪郭の earcut シャードメッシュ(移植元: PoC 5)。"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from typing import assert_never

import cv2
import mapbox_earcut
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

FILL_BRIGHTNESS_SPAN = 0.25
VIDEO_BRIGHTNESS_SPAN = 0.3

DEFAULT_SEED = 0
DEFAULT_SHADE = 1.0
SEED_OFFSET_SCALE = 74.7  # 既存係数 127.1/311.7 と周期が偶然重ならない無理数風の値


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


class SeedSource(StrEnum):
    INDEX = "index"
    POSITION = "position"


DEFAULT_SEED_SOURCE = SeedSource.INDEX


def seeds_at(
    centroids: npt.NDArray[np.float32], seed: int = DEFAULT_SEED
) -> npt.NDArray[np.float32]:
    """(T, 2) の重心(working px)から位置ハッシュ seed (T,) を返す。

    1 working px に floor 量子化してからハッシュするため、輪郭の煮え立ちによる
    1px 未満の重心の揺れでは seed(= 色)が変わらない。三角形の通し番号に
    依存しないので、三角形数の増減が他の三角形の色に波及しない。
    式はデモ WGSL の fract(sin(dot(p, (127.1, 311.7))) * 43758.5453) の 2D 版。
    float64 に昇格してから sin を取る — float32 のまま掛けると引数が
    数千のオーダーになり、43758.5453 倍の増幅で math.sin(float64) 基準の
    期待値と大きくずれる(1e-3 rad の誤差が sin 後に約 40 まで拡大する)。
    seed はハッシュ位相へのグローバルオフセット。同じ seed なら常に同じ
    パターンを再現する。
    """
    q = np.floor(centroids).astype(np.float64)
    s = np.sin(q[:, 0] * 127.1 + q[:, 1] * 311.7 + float(seed) * SEED_OFFSET_SCALE) * 43758.5453
    return (s - np.floor(s)).astype(np.float32)


def triangle_seeds(
    source: SeedSource,
    centroids: npt.NDArray[np.float32],
    start_index: int,
    seed: int,
) -> npt.NDArray[np.float32]:
    """seed 導出の分岐。INDEX は従来の通し番号列で、per-triangle の math.sin 経路を
    維持すること — np.sin に置き換えると libm の ULP 差で従来系列とのビット同一性が
    壊れうる。"""
    match source:
        case SeedSource.INDEX:
            return np.array(
                [seed_of(start_index + seed + t) for t in range(len(centroids))],
                dtype=np.float32,
            )
        case SeedSource.POSITION:
            return seeds_at(centroids, seed)
        case _ as unreachable:
            assert_never(unreachable)


def _scale_color(color: ColorBGR, factor: float) -> ColorBGR:
    b, g, r = color
    return (int(b * factor), int(g * factor), int(r * factor))


def fill_color(band: int, seed: float, shade: float = DEFAULT_SHADE) -> ColorBGR:
    base = PALETTE_BGR[band % len(PALETTE_BGR)]
    return _scale_color(base, 1.0 - FILL_BRIGHTNESS_SPAN * shade * (1.0 - seed))


def video_color(sample_bgr: ColorBGR, seed: float, shade: float = DEFAULT_SHADE) -> ColorBGR:
    return _scale_color(sample_bgr, 1.0 - VIDEO_BRIGHTNESS_SPAN * shade * (1.0 - seed))


FILL_QUANTIZE_LEVELS = 16


def quantize_seed(seed: float) -> float:
    """0.0–1.0 の連続 seed を `FILL_QUANTIZE_LEVELS` 段階の代表値に丸める。

    fill/wire 専用: 同じレベルの三角形は同色になるため、render_soup が
    band × レベルごとにグループ化して cv2.fillPoly/polylines の呼び出し回数を
    減らせる(プロファイルで支配的だった fillPoly per-triangle ループの対策)。
    video モードの重心色(video_color)はこの丸めの対象外 — 色味維持のステーク
    ホルダー決定により連続 seed のまま使う。
    """
    level = min(FILL_QUANTIZE_LEVELS - 1, math.floor(seed * FILL_QUANTIZE_LEVELS))
    return (level + 0.5) / FILL_QUANTIZE_LEVELS


def fill_color_quantized(band: int, seed: float, shade: float = DEFAULT_SHADE) -> ColorBGR:
    return fill_color(band, quantize_seed(seed), shade)


def to_luminance(bgr: MatLike) -> npt.NDArray[np.uint8]:
    """BT.601 整数近似 (r*77 + g*150 + b*29) >> 8。デモの toLuminance と同一。"""
    b = bgr[:, :, 0].astype(np.uint32)
    g = bgr[:, :, 1].astype(np.uint32)
    r = bgr[:, :, 2].astype(np.uint32)
    return ((r * 77 + g * 150 + b * 29) >> 8).astype(np.uint8)


DEFAULT_SMOOTH = 0.0


def smooth_field(
    field: npt.NDArray[np.uint8],
    prev: npt.NDArray[np.float32] | None,
    smooth: float,
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.float32] | None]:
    """輝度フィールドの時間 EMA。カメラノイズ由来の輪郭の煮え立ちを抑える。

    ゲート前の生輝度に適用する前提(ゲート後に平滑化すると人物移動時に
    マスク外へシャードが残像として漏れる)。smooth=0 は完全な恒等で
    累積も持たない。累積サイズが合わない時(working_width 変更等)は捨てて
    新フィールドから再スタートする。
    """
    if smooth == 0.0:
        return field, None
    if prev is None or prev.shape != field.shape:
        acc = field.astype(np.float32)
    else:
        blended = smooth * prev + (1.0 - smooth) * field.astype(np.float32)
        # 実行時は NEP 50 で float32 のままだが、numpy stub の静的推論は
        # float64 に広がるため型を固定する
        acc = blended.astype(np.float32)
    return np.rint(acc).astype(np.uint8), acc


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
    # cv2's stubs declare hierarchy as never-None, but at runtime findContours
    # returns None (not an empty array) when the mask has zero contours -
    # verified empirically; test_empty_field_yields_nothing exercises this path.
    if hierarchy is None:  # pyright: ignore[reportUnnecessaryComparison]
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
    source: SeedSource = DEFAULT_SEED_SOURCE,
    seed: int = DEFAULT_SEED,
    seed_base: int = 0,
) -> tuple[npt.NDArray[np.float32], int]:
    """ポリゴン群を earcut し、[x, y, cx, cy, seed, band] × 頂点の soup を返す。"""
    chunks: list[npt.NDArray[np.float32]] = []
    total_tri_count = 0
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
        seeds = triangle_seeds(source, centroids, seed_base + total_tri_count, seed)
        scale = np.array([inv_w, inv_h], dtype=np.float32)
        chunk = np.empty((tri_count, 3, FLOATS_PER_VERTEX), dtype=np.float32)
        chunk[:, :, 0:2] = tri * scale
        chunk[:, :, 2:4] = (centroids * scale)[:, np.newaxis, :]
        chunk[:, :, 4] = seeds[:, np.newaxis]
        chunk[:, :, 5] = float(band)
        chunks.append(chunk.reshape(-1, FLOATS_PER_VERTEX))
        total_tri_count += tri_count
    if not chunks:
        return np.empty((0, FLOATS_PER_VERTEX), dtype=np.float32), total_tri_count
    return np.concatenate(chunks), total_tri_count


def build_soup(
    field: npt.NDArray[np.uint8],
    thresholds: tuple[float, ...],
    tolerance: float,
    source: SeedSource = DEFAULT_SEED_SOURCE,
    seed: int = DEFAULT_SEED,
) -> npt.NDArray[np.float32]:
    height, width = field.shape
    inv_w = 1.0 / width
    inv_h = 1.0 / height
    chunks: list[npt.NDArray[np.float32]] = []
    seed_base = 0
    for band, threshold in enumerate(thresholds):
        polys = band_polygons(field, threshold, tolerance)
        soup, tri_count = triangulate_band(polys, band, inv_w, inv_h, source, seed, seed_base)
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
    mode: Mode,
    band: int,
    seed: float,
    centroid_px: tuple[int, int],
    source_bgr: MatLike,
    shade: float = DEFAULT_SHADE,
) -> ColorBGR:
    match mode:
        case Mode.FILL | Mode.WIRE:
            return fill_color(band, seed, shade)
        case Mode.VIDEO:
            cx, cy = centroid_px
            b, g, r = source_bgr[cy, cx]
            return video_color((int(b), int(g), int(r)), seed, shade)
        case _ as unreachable:
            assert_never(unreachable)


def _fill_group(canvas: MatLike, polys: list[npt.NDArray[np.int32]], color: ColorBGR) -> None:
    cv2.fillPoly(canvas, polys, color, cv2.LINE_AA)


def _wire_group(canvas: MatLike, polys: list[npt.NDArray[np.int32]], color: ColorBGR) -> None:
    cv2.polylines(canvas, polys, True, color, WIRE_THICKNESS_PX, cv2.LINE_AA)


def _render_soup_grouped(
    canvas: MatLike,
    tris: npt.NDArray[np.float32],
    points: npt.NDArray[np.int32],
    draw_group: Callable[[MatLike, list[npt.NDArray[np.int32]], ColorBGR], None],
    shade: float = DEFAULT_SHADE,
) -> None:
    """fill/wire 用: band × 量子化 seed でグループ化し、同色の三角形をまとめて 1 回で描く。

    per-triangle で fillPoly/polylines を呼ぶより Python 側の呼び出し回数を
    大きく減らせる(プロファイルで render_soup が支配的段階の一つだったため)。
    """
    bands = tris[:, 0, 5].astype(np.int32)
    seeds = tris[:, 0, 4]
    groups: dict[tuple[int, float], list[npt.NDArray[np.int32]]] = {}
    for t in range(len(tris)):
        band = int(bands[t])
        level_seed = quantize_seed(float(seeds[t]))
        groups.setdefault((band, level_seed), []).append(points[t])
    for (band, level_seed), polys in groups.items():
        color = fill_color_quantized(band, level_seed, shade)
        draw_group(canvas, polys, color)


def _render_soup_video(
    canvas: MatLike,
    tris: npt.NDArray[np.float32],
    points: npt.NDArray[np.int32],
    scale: npt.NDArray[np.float32],
    source_bgr: MatLike,
    height: int,
    width: int,
    shade: float = DEFAULT_SHADE,
) -> None:
    """video 用: 重心の実ピクセル色を使うため band/seed では同色にならず per-triangle のまま。"""
    centroids = np.clip(
        (tris[:, 0, 2:4] * scale).astype(np.int32),
        0,
        np.array([width - 1, height - 1]),
    )
    for t in range(len(tris)):
        band = int(tris[t, 0, 5])
        seed = float(tris[t, 0, 4])
        centroid_px = (int(centroids[t, 0]), int(centroids[t, 1]))
        color = _triangle_color(Mode.VIDEO, band, seed, centroid_px, source_bgr, shade)
        cv2.fillPoly(canvas, [points[t]], color, cv2.LINE_AA)


def render_soup(
    canvas: MatLike,
    soup: npt.NDArray[np.float32],
    mode: Mode,
    source_bgr: MatLike,
    shade: float = DEFAULT_SHADE,
) -> None:
    if soup.size == 0:
        return
    height, width = canvas.shape[:2]
    tris = soup.reshape(-1, 3, FLOATS_PER_VERTEX)
    scale = np.array([width, height], dtype=np.float32)
    points = (tris[:, :, 0:2] * scale).astype(np.int32)  # (T, 3, 2) 出力解像度 px
    match mode:
        case Mode.WIRE:
            _render_soup_grouped(canvas, tris, points, _wire_group, shade)
        case Mode.FILL:
            _render_soup_grouped(canvas, tris, points, _fill_group, shade)
        case Mode.VIDEO:
            _render_soup_video(canvas, tris, points, scale, source_bgr, height, width, shade)
        case _ as unreachable:
            assert_never(unreachable)


def gate_field(
    field: npt.NDArray[np.uint8], person_mask: npt.NDArray[np.uint8]
) -> npt.NDArray[np.uint8]:
    """輝度フィールドを人物マスクでゲートする(人物外 = 0 → バンド輪郭が体内だけを走る)。"""
    gated: npt.NDArray[np.uint8] = np.where(person_mask > 0, field, np.uint8(0))
    return gated


COLOR_FILL_BGR: ColorBGR = (10, 10, 10)  # #0a0a0a — PoC4 と同じ不透明センサーフィル


@lru_cache(maxsize=4)
def _fill_canvas(height: int, width: int) -> MatLike:
    """`COLOR_FILL_BGR` で塗り潰した cv2.copyTo 用の src イメージをキャッシュする。

    `canvas[mask > 0] = COLOR_FILL_BGR` の boolean fancy-index 代入はスカラー
    ループになり 1080p で 22ms 前後かかっていた(プロファイル実測)。同じ
    (height, width) が毎フレーム繰り返されるフレームサイズ固定のストリームでは、
    定数塗り潰し画像を使い回す cv2.copyTo が同じ結果をほぼ無視できるコストで出す。
    lru_cache で使い回す配列なので、呼び出し側が誤って書き込んで次回以降の呼び出しを
    壊さないよう read-only にしておく(cv2.copyTo は src を読むだけなので影響しない)。
    """
    canvas = np.full((height, width, 3), COLOR_FILL_BGR, dtype=np.uint8)
    canvas.setflags(write=False)
    return canvas


DEFAULT_BANDS = 8
DEFAULT_SPREAD = 1.0
DEFAULT_LFO_RATE = 0.98  # Genovese の採用値
DEFAULT_LFO_DEPTH = 0.21  # Genovese の採用値
DEFAULT_TOLERANCE = 3.0
DEFAULT_WORKING_WIDTH = 120
DEFAULT_MODE = Mode.VIDEO
DEFAULT_EFFECT_FPS = 0.0  # 0 = 毎 render tick 再構築(従来挙動)


@dataclass(frozen=True)
class PolytraceParams:
    bands: int = DEFAULT_BANDS
    spread: float = DEFAULT_SPREAD
    lfo_rate: float = DEFAULT_LFO_RATE
    lfo_depth: float = DEFAULT_LFO_DEPTH
    tolerance: float = DEFAULT_TOLERANCE
    mode: Mode = DEFAULT_MODE
    working_width: int = DEFAULT_WORKING_WIDTH
    explode: float = 0.0
    rotate: float = 0.0
    jitter: float = 0.0
    smooth: float = DEFAULT_SMOOTH
    effect_fps: float = DEFAULT_EFFECT_FPS
    seed_source: SeedSource = DEFAULT_SEED_SOURCE
    seed: int = DEFAULT_SEED
    shade: float = DEFAULT_SHADE


@dataclass(frozen=True)
class PolytraceState:
    """`process_frame` 呼び出し間で引き回す時系列状態。

    process_frame を pure に保つため、mutable なエフェクトクラスではなく
    frozen dataclass を引数/戻り値で受け渡す。render loop(メインスレッド)
    だけが読み書きするのでロックは不要。
    """

    smoothed_field: npt.NDArray[np.float32] | None = None
    held_soup: npt.NDArray[np.float32] | None = None
    next_effect_tick: float = 0.0


def working_size(frame_w: int, frame_h: int, working_width: int) -> tuple[int, int]:
    return working_width, round(working_width * frame_h / frame_w)


def process_frame(
    frame_bgr: MatLike,
    params: PolytraceParams,
    person_mask_work: npt.NDArray[np.uint8] | None,
    time_sec: float,
    state: PolytraceState,
) -> tuple[MatLike, int, PolytraceState]:
    """1 フレームを処理し `(出力フレーム, 三角形数, 新 state)` を返す。

    三角形数は apply_shatter の前後で変わらない(頂点の変形だけで soup の
    行数は不変)ため apply_shatter 後に数えて構わない。呼び出し側はこれを
    fx コスト診断に使う: 三角形数が同じままフレーム時間だけ伸びていれば
    「同じシャード数で遅い」(GIL 競合など)、三角形数自体が増えていれば
    「シャードが増えた」ことによるコスト増と切り分けられる。
    """
    frame_h, frame_w = frame_bgr.shape[:2]
    work_w, work_h = working_size(frame_w, frame_h, params.working_width)
    # INTER_AREA は 1080p→ww120 のような大幅縮小で遅い実装経路に入る(実測 8ms 前後)。
    # フォールバック: INTER_LINEAR に切り替え(プロファイルで GO 施策後も 14ms を
    # 割り切れなかったため)。輝度バンド輪郭の下地に使うだけで見た目の劣化は
    # 無視できる(preview で目視確認済み)。
    small = cv2.resize(frame_bgr, (work_w, work_h), interpolation=cv2.INTER_LINEAR)
    field = to_luminance(small)
    field, smoothed_acc = smooth_field(field, state.smoothed_field, params.smooth)
    if person_mask_work is not None:
        field = gate_field(field, person_mask_work)
    held_soup = state.held_soup
    # pyright は `rebuild = (... or held_soup is None or ...)` のような bool
    # 変数を経由すると held_soup の None 除外を else 節へ引き継げないため、
    # 条件を if 自体に直接書いて else 節での narrowing を効かせる。
    if params.effect_fps == 0.0 or held_soup is None or time_sec >= state.next_effect_tick:
        thresholds = compute_thresholds(
            params.bands, params.spread, params.lfo_rate, params.lfo_depth, time_sec
        )
        soup = build_soup(field, thresholds, params.tolerance, params.seed_source, params.seed)
        soup = apply_shatter(soup, time_sec, params.explode, params.rotate, params.jitter)
        if params.effect_fps > 0.0:
            # render loop(pipeline.py)と同じスパイラル防止則: 遅延しても
            # 1 interval 分しか巻き戻さない(ないと停滞後に間隔ゼロの
            # 再構築バーストが起こる)。
            interval = 1.0 / params.effect_fps
            next_effect_tick = max(state.next_effect_tick + interval, time_sec - interval)
        else:
            next_effect_tick = state.next_effect_tick
    else:
        soup = held_soup
        next_effect_tick = state.next_effect_tick
    triangle_count = len(soup) // 3

    if person_mask_work is None:
        canvas = np.zeros_like(frame_bgr)
    else:
        canvas = frame_bgr.copy()
        mask_full = cv2.resize(
            person_mask_work, (frame_w, frame_h), interpolation=cv2.INTER_NEAREST
        )
        cv2.copyTo(_fill_canvas(frame_h, frame_w), mask_full, canvas)
    render_soup(canvas, soup, params.mode, frame_bgr, params.shade)
    new_state = PolytraceState(
        smoothed_field=smoothed_acc,
        held_soup=soup,
        next_effect_tick=next_effect_tick,
    )
    return canvas, triangle_count, new_state
