# PoC 5: PolyTrace FX 移植(全身検出 + 輝度バンド earcut シャードメッシュ)実装計画

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Genovese(VJ ソフト)の polytrace FX(輝度バンド輪郭 → earcut 三角形スープ → シャード描画)を Python に移植し、yolo11n-seg の人物マスクでゲートして「全身を隠すマスクエフェクト」として成立するかを PoC で検証する。

**Architecture:** 元ネタ(`~/Downloads/earcut` デモ / Genovese `polytrace-composite` ブランチ)の CPU パイプライン 4 段(輝度化 → しきい値バンド → 輪郭抽出+入れ子分類+earcut → シャード描画)を numpy / OpenCV / mapbox-earcut で移植する。marching squares + 入れ子分類は `cv2.findContours(RETR_CCOMP)` が一撃で代替。描画は GPU シェーダの代わりに `cv2.fillPoly` / `cv2.polylines`。人物ゲートは輝度フィールドへの人物マスク乗算(人物外=0)で実現し、CLI フラグで全画面モードとも切替可能にする。

**Tech Stack:** Python 3.12 / uv / OpenCV / numpy / mapbox-earcut(新規追加)/ ultralytics yolo11n-seg(導入済み)/ web_cam_mask.core(capture/sink/frames)

## Global Constraints

- パッケージ管理は **uv**(`uv add` / `uv run`)。node 系は使わない
- t-wada TDD: **red を見てから green**(テスト失敗の確認ステップを飛ばさない)
- Python を書く前に該当 skill を invoke: `precise-type-modeling` / `branching-modeled-state-with-match` / `explicit-primitive-conversion`(全タスク該当)
- `Any` / `dict[str, Any]` / `cast()` 禁止。状態は Literal タグ or StrEnum、分岐は `match` + `assert_never`
- 品質ゲート(各タスク完了時に全部実行): `uv run ruff check pocs tests` / `uv run pyright` / `uv run pytest`
- **勝手に commit しない**。全タスク完了後に difit を起動してステークホルダー review → 承認後に commit
- 実装 subagent は **sonnet5** を指定
- 行長 100(ruff 設定)

## 確定済み要件(2026-07-06 ステークホルダー確認)

1. 実装場所: **PoC 5**(`pocs/poc5_polytrace.py`)。core への統合は検証後の別タスク
2. マスク対象: **映った人全員**(few-shot 顔認識との紐付けは core 統合時)
3. 移植範囲: **luma polytrace + shatter**(motion は core 統合時に判断。Mix / feedback trail / clipOp / extrude はスコープ外)
4. 適用範囲: **人物ゲート / 全画面の両対応**(CLI フラグ `--gate/--no-gate`、既定 gate)
5. 人物ゲート時は人物シルエットを不透明フィル `#0a0a0a` で塗ってからシャードを描く(下地の人物を完全に隠す)

## 検証済みの事実(2026-07-06 実測)

- `mapbox-earcut` 2.0.0(2025-11 更新、wheel あり): 凹17頂点ポリゴンの三角化 1.1µs/回。穴あき対応(rings 形式)
- `yolo11n-seg`(ultralytics 8.4.89): 1280x720 で **22.2ms/frame = 45fps**(この Mac、person 4人)。`res.masks.xy` でシルエットポリゴン、`res.masks.data` でマスクテンソルが直接取れる
- モデルファイルは初回 predict 時に CWD へ自動 DL される(`yolo11n-seg.pt` 6.2MB が既に repo 直下にある → Task 1 で .gitignore)

## 移植元アルゴリズム(参照: `~/Downloads/earcut/src/`、Genovese spec `docs/superpowers/specs/2026-07-03-polytrace-fx-design.md`)

```
[輝度化]              [バンド]                [メッシュ生成]            [描画]
BT.601 整数近似        base=255(i+1)/(bands+1)  mask = field >= th       fill: PALETTE[band%8]*(0.75+0.25*seed)
(r*77+g*150+b*29)>>8  th=clamp(1..254,          → findContours(CCOMP)    wire: 三角形エッジ線
働き解像度 320 幅       128+(base-128)*spread     → approxPolyDP(tol)      video: 重心画素色*(0.7+0.3*seed)
                       + lfoDepth*60*            → earcut(穴対応)         shatter: 重心まわり回転+seed方向飛散
                       sin(2π*lfoRate*t))        → soup[x,y,cx,cy,seed,band]
```

頂点フォーマット(デモと同一): 1 頂点 = `[x, y, centroidX, centroidY, seed, bandIndex]`(6 float、座標は働き解像度で正規化 [0,1])。seed は `frac(sin(i*127.1+311.7)*43758.5453)`(三角形単位の決定的擬似乱数)。

---

### Task 1: 依存追加 + しきい値・seed・パレット純関数

**Files:**
- Modify: `pyproject.toml`(uv add 経由)
- Modify: `.gitignore`
- Create: `pocs/poc5_polytrace.py`
- Create: `tests/test_poc5.py`

**Interfaces:**
- Produces: `compute_thresholds(bands: int, spread: float, lfo_rate: float, lfo_depth: float, time_sec: float) -> tuple[float, ...]`
- Produces: `seed_of(i: int) -> float`
- Produces: `PALETTE_BGR: tuple[ColorBGR, ...]`(8色)、`fill_color(band: int, seed: float) -> ColorBGR`、`video_color(sample_bgr: tuple[int, int, int], seed: float) -> ColorBGR`
- Produces: 型エイリアス `ColorBGR = tuple[int, int, int]`

- [ ] **Step 1: 依存とモデルファイルの整備**

```bash
uv add mapbox-earcut
```

`.gitignore` 末尾に追記:

```gitignore
# ultralytics が predict 時に CWD へ自動 DL するモデル重み
*.pt
```

- [ ] **Step 2: failing test を書く**

`tests/test_poc5.py` を新規作成:

```python
import math

import pytest
from poc5_polytrace import (
    PALETTE_BGR,
    compute_thresholds,
    fill_color,
    seed_of,
    video_color,
)


class TestComputeThresholds:
    def test_spread_one_gives_evenly_spaced_bases(self) -> None:
        # base = 255*(i+1)/(bands+1)、spread=1 は base そのまま
        ts = compute_thresholds(bands=3, spread=1.0, lfo_rate=0.0, lfo_depth=0.0, time_sec=0.0)
        assert ts == pytest.approx((255 / 4, 255 * 2 / 4, 255 * 3 / 4))

    def test_spread_zero_collapses_to_center(self) -> None:
        ts = compute_thresholds(bands=4, spread=0.0, lfo_rate=0.0, lfo_depth=0.0, time_sec=0.0)
        assert ts == pytest.approx((128.0, 128.0, 128.0, 128.0))

    def test_lfo_shifts_all_thresholds(self) -> None:
        # lfoDepth * 60 * sin(2π * lfoRate * t)。rate=1Hz, t=0.25s → sin(π/2)=1 → +60*depth
        base = compute_thresholds(bands=1, spread=1.0, lfo_rate=0.0, lfo_depth=0.0, time_sec=0.0)
        shifted = compute_thresholds(bands=1, spread=1.0, lfo_rate=1.0, lfo_depth=0.5, time_sec=0.25)
        assert shifted[0] == pytest.approx(base[0] + 30.0)

    def test_clamped_to_1_254(self) -> None:
        ts = compute_thresholds(bands=2, spread=2.0, lfo_rate=1.0, lfo_depth=1.0, time_sec=0.25)
        assert all(1.0 <= t <= 254.0 for t in ts)


class TestSeedOf:
    def test_deterministic(self) -> None:
        assert seed_of(42) == seed_of(42)

    def test_in_unit_range(self) -> None:
        assert all(0.0 <= seed_of(i) < 1.0 for i in range(1000))

    def test_matches_demo_formula(self) -> None:
        s = math.sin(7 * 127.1 + 311.7) * 43758.5453
        assert seed_of(7) == pytest.approx(s - math.floor(s))


class TestColors:
    def test_palette_has_eight_colors(self) -> None:
        assert len(PALETTE_BGR) == 8
        assert all(len(c) == 3 for c in PALETTE_BGR)

    def test_fill_color_scales_brightness_by_seed(self) -> None:
        dark = fill_color(band=7, seed=0.0)
        bright = fill_color(band=7, seed=1.0)
        # 0.75 + 0.25*seed の明度ゆらぎ
        assert all(d <= b for d, b in zip(dark, bright, strict=True))
        assert bright == PALETTE_BGR[7]

    def test_fill_color_wraps_band_index(self) -> None:
        assert fill_color(band=9, seed=1.0) == fill_color(band=1, seed=1.0)

    def test_video_color_scales_sample(self) -> None:
        assert video_color((100, 200, 50), seed=1.0) == (100, 200, 50)
        assert video_color((100, 200, 50), seed=0.0) == (70, 140, 35)
```

- [ ] **Step 3: red を確認**

Run: `uv run pytest tests/test_poc5.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'poc5_polytrace'`

- [ ] **Step 4: 実装**

`pocs/poc5_polytrace.py` を新規作成:

```python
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
```

- [ ] **Step 5: green + 品質ゲートを確認**

Run: `uv run pytest tests/test_poc5.py -v && uv run ruff check pocs tests && uv run pyright`
Expected: 全 PASS / エラーなし

---

### Task 2: 輝度化 + バンド輪郭抽出(入れ子分類つき)

**Files:**
- Modify: `pocs/poc5_polytrace.py`
- Modify: `tests/test_poc5.py`

**Interfaces:**
- Consumes: なし(Task 1 と独立)
- Produces: `to_luminance(bgr: MatLike) -> npt.NDArray[np.uint8]`
- Produces: `PolygonWithHoles`(frozen dataclass: `outer: Loop`, `holes: tuple[Loop, ...]`。`Loop = npt.NDArray[np.float32]` 形状 (N,2))
- Produces: `band_polygons(field: npt.NDArray[np.uint8], threshold: float, tolerance: float) -> list[PolygonWithHoles]`

- [ ] **Step 1: failing test を書く**

`tests/test_poc5.py` に追記:

```python
import numpy as np
from poc5_polytrace import PolygonWithHoles, band_polygons, to_luminance


class TestToLuminance:
    def test_matches_bt601_integer_formula(self) -> None:
        # BGR 単一画素。(r*77 + g*150 + b*29) >> 8
        bgr = np.array([[[50, 200, 100]]], dtype=np.uint8)
        lum = to_luminance(bgr)
        assert lum.dtype == np.uint8
        assert int(lum[0, 0]) == (100 * 77 + 200 * 150 + 50 * 29) >> 8

    def test_shape_is_hw(self) -> None:
        bgr = np.zeros((4, 6, 3), dtype=np.uint8)
        assert to_luminance(bgr).shape == (4, 6)


def _square_field(size: int = 40, lo: int = 0, hi: int = 200) -> np.ndarray:
    field = np.full((size, size), lo, dtype=np.uint8)
    field[8:32, 8:32] = hi
    return field


class TestBandPolygons:
    def test_solid_square_yields_one_polygon_no_holes(self) -> None:
        polys = band_polygons(_square_field(), threshold=100.0, tolerance=1.0)
        assert len(polys) == 1
        assert polys[0].holes == ()
        assert len(polys[0].outer) >= 4

    def test_square_with_hole_yields_one_polygon_one_hole(self) -> None:
        field = _square_field()
        field[16:24, 16:24] = 0  # 中央に穴
        polys = band_polygons(field, threshold=100.0, tolerance=1.0)
        assert len(polys) == 1
        assert len(polys[0].holes) == 1

    def test_empty_field_yields_nothing(self) -> None:
        field = np.zeros((40, 40), dtype=np.uint8)
        assert band_polygons(field, threshold=100.0, tolerance=1.0) == []

    def test_tolerance_reduces_vertex_count(self) -> None:
        # 円は tolerance を上げるほど頂点が減る
        field = np.zeros((80, 80), dtype=np.uint8)
        yy, xx = np.mgrid[0:80, 0:80]
        field[(yy - 40) ** 2 + (xx - 40) ** 2 <= 30**2] = 200
        fine = band_polygons(field, threshold=100.0, tolerance=0.5)
        coarse = band_polygons(field, threshold=100.0, tolerance=6.0)
        assert len(coarse[0].outer) < len(fine[0].outer)
```

- [ ] **Step 2: red を確認**

Run: `uv run pytest tests/test_poc5.py -v -k "Luminance or BandPolygons"`
Expected: FAIL — `ImportError: cannot import name 'to_luminance'`

- [ ] **Step 3: 実装**

`pocs/poc5_polytrace.py` に追記(import 部は先頭にまとめる):

```python
from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt
from cv2.typing import MatLike

Loop = npt.NDArray[np.float32]

MIN_LOOP_POINTS = 3
HIERARCHY_NO_PARENT = -1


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
```

- [ ] **Step 4: green + 品質ゲートを確認**

Run: `uv run pytest tests/test_poc5.py -v && uv run ruff check pocs tests && uv run pyright`
Expected: 全 PASS

---

### Task 3: earcut 三角形スープ生成

**Files:**
- Modify: `pocs/poc5_polytrace.py`
- Modify: `tests/test_poc5.py`

**Interfaces:**
- Consumes: `PolygonWithHoles`, `seed_of`, `compute_thresholds`, `band_polygons`(Task 1-2)
- Produces: `FLOATS_PER_VERTEX = 6`
- Produces: `triangulate_band(polys: list[PolygonWithHoles], band: int, inv_w: float, inv_h: float, seed_base: int) -> tuple[npt.NDArray[np.float32], int]`(戻りは (頂点数,6) の soup と三角形数)
- Produces: `build_soup(field: npt.NDArray[np.uint8], thresholds: tuple[float, ...], tolerance: float) -> npt.NDArray[np.float32]`

- [ ] **Step 1: failing test を書く**

`tests/test_poc5.py` に追記:

```python
from poc5_polytrace import FLOATS_PER_VERTEX, build_soup, triangulate_band


def _square_poly(size: float = 10.0) -> PolygonWithHoles:
    outer = np.array([[0, 0], [size, 0], [size, size], [0, size]], dtype=np.float32)
    return PolygonWithHoles(outer=outer, holes=())


class TestTriangulateBand:
    def test_square_yields_two_triangles(self) -> None:
        soup, tri_count = triangulate_band([_square_poly()], band=2, inv_w=0.1, inv_h=0.1, seed_base=0)
        assert tri_count == 2
        assert soup.shape == (6, FLOATS_PER_VERTEX)

    def test_vertex_layout_and_normalization(self) -> None:
        soup, _ = triangulate_band([_square_poly(10.0)], band=3, inv_w=0.1, inv_h=0.1, seed_base=0)
        # x, y は inv_w/inv_h で正規化済み
        assert soup[:, 0].max() == pytest.approx(1.0)
        assert soup[:, 1].max() == pytest.approx(1.0)
        # 三角形内の 3 頂点は同じ重心・seed・band を共有する
        tri = soup[0:3]
        assert len(set(tri[:, 2].tolist())) == 1
        assert len(set(tri[:, 4].tolist())) == 1
        assert all(v == 3.0 for v in soup[:, 5])
        # 重心は 3 頂点の平均
        assert tri[0, 2] == pytest.approx(float(tri[:, 0].mean()))

    def test_hole_is_respected(self) -> None:
        outer = np.array([[0, 0], [30, 0], [30, 30], [0, 30]], dtype=np.float32)
        hole = np.array([[10, 10], [20, 10], [20, 20], [10, 20]], dtype=np.float32)
        poly = PolygonWithHoles(outer=outer, holes=(hole,))
        soup, tri_count = triangulate_band([poly], band=0, inv_w=1 / 30, inv_h=1 / 30, seed_base=0)
        assert tri_count > 2  # 穴なしなら 2。穴があるとリング状に分割される
        # どの三角形の重心も穴の内側に落ちない
        centroids = soup[::3, 2:4] * 30.0
        inside_hole = (
            (centroids[:, 0] > 10) & (centroids[:, 0] < 20)
            & (centroids[:, 1] > 10) & (centroids[:, 1] < 20)
        )
        assert not inside_hole.any()

    def test_seed_base_changes_seeds(self) -> None:
        a, _ = triangulate_band([_square_poly()], band=0, inv_w=0.1, inv_h=0.1, seed_base=0)
        b, _ = triangulate_band([_square_poly()], band=0, inv_w=0.1, inv_h=0.1, seed_base=100)
        assert a[0, 4] != b[0, 4]


class TestBuildSoup:
    def test_multi_band_field(self) -> None:
        field = _square_field(40, lo=0, hi=200)
        field[12:28, 12:28] = 250  # 内側に明るい第二バンド領域
        soup = build_soup(field, thresholds=(100.0, 225.0), tolerance=1.0)
        assert soup.shape[1] == FLOATS_PER_VERTEX
        bands = set(soup[:, 5].tolist())
        assert bands == {0.0, 1.0}

    def test_empty_field_yields_empty_soup(self) -> None:
        field = np.zeros((40, 40), dtype=np.uint8)
        soup = build_soup(field, thresholds=(100.0,), tolerance=1.0)
        assert soup.shape == (0, FLOATS_PER_VERTEX)
```

- [ ] **Step 2: red を確認**

Run: `uv run pytest tests/test_poc5.py -v -k "Triangulate or BuildSoup"`
Expected: FAIL — `ImportError: cannot import name 'triangulate_band'`

- [ ] **Step 3: 実装**

`pocs/poc5_polytrace.py` に追記(import: `import mapbox_earcut`):

```python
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
        seeds = np.array(
            [seed_of(tri_counter + t) for t in range(tri_count)], dtype=np.float32
        )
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
```

- [ ] **Step 4: green + 品質ゲートを確認**

Run: `uv run pytest tests/test_poc5.py -v && uv run ruff check pocs tests && uv run pyright`
Expected: 全 PASS

---

### Task 4: shatter 頂点変形(numpy ベクトル化)

**Files:**
- Modify: `pocs/poc5_polytrace.py`
- Modify: `tests/test_poc5.py`

**Interfaces:**
- Consumes: soup 形式 (N,6)(Task 3)
- Produces: `apply_shatter(soup: npt.NDArray[np.float32], time_sec: float, explode: float, rotate: float, jitter: float) -> npt.NDArray[np.float32]`

移植元(デモ WGSL vs シェーダ):

```
a   = rotate * time * (seed - 0.5) * 4.0 + jitter * sin(time * (1.0 + seed * 5.0)) * 0.5
rel = pos - center → 角度 a で回転
dir = (cos(seed*2π), sin(seed*2π))
pos' = center + rel_rotated + dir * explode * (0.2 + 0.8 * seed)
```

- [ ] **Step 1: failing test を書く**

`tests/test_poc5.py` に追記:

```python
from poc5_polytrace import apply_shatter


def _sample_soup() -> np.ndarray:
    soup, _ = triangulate_band([_square_poly(10.0)], band=0, inv_w=0.1, inv_h=0.1, seed_base=0)
    return soup


class TestApplyShatter:
    def test_zero_params_is_identity(self) -> None:
        soup = _sample_soup()
        out = apply_shatter(soup, time_sec=1.0, explode=0.0, rotate=0.0, jitter=0.0)
        np.testing.assert_array_equal(out, soup)

    def test_input_is_not_mutated(self) -> None:
        soup = _sample_soup()
        original = soup.copy()
        apply_shatter(soup, time_sec=1.0, explode=0.3, rotate=1.0, jitter=0.5)
        np.testing.assert_array_equal(soup, original)

    def test_explode_shifts_by_seed_direction(self) -> None:
        soup = _sample_soup()
        out = apply_shatter(soup, time_sec=0.0, explode=0.1, rotate=0.0, jitter=0.0)
        seed = float(soup[0, 4])
        k = 0.1 * (0.2 + 0.8 * seed)
        expected_dx = math.cos(seed * 2.0 * math.pi) * k
        assert float(out[0, 0] - soup[0, 0]) == pytest.approx(expected_dx, abs=1e-6)

    def test_rotation_preserves_distance_to_centroid(self) -> None:
        soup = _sample_soup()
        out = apply_shatter(soup, time_sec=2.0, explode=0.0, rotate=1.5, jitter=0.0)
        d_before = np.hypot(soup[:, 0] - soup[:, 2], soup[:, 1] - soup[:, 3])
        d_after = np.hypot(out[:, 0] - soup[:, 2], out[:, 1] - soup[:, 3])
        np.testing.assert_allclose(d_after, d_before, rtol=1e-5)

    def test_empty_soup_passthrough(self) -> None:
        empty = np.empty((0, FLOATS_PER_VERTEX), dtype=np.float32)
        assert apply_shatter(empty, 1.0, 0.5, 0.5, 0.5).shape == (0, FLOATS_PER_VERTEX)
```

- [ ] **Step 2: red を確認**

Run: `uv run pytest tests/test_poc5.py -v -k ApplyShatter`
Expected: FAIL — `ImportError: cannot import name 'apply_shatter'`

- [ ] **Step 3: 実装**

```python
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
```

- [ ] **Step 4: green + 品質ゲートを確認**

Run: `uv run pytest tests/test_poc5.py -v && uv run ruff check pocs tests && uv run pyright`
Expected: 全 PASS

---

### Task 5: シャード描画(fill / wire / video)

**Files:**
- Modify: `pocs/poc5_polytrace.py`
- Modify: `tests/test_poc5.py`

**Interfaces:**
- Consumes: soup 形式、`fill_color` / `video_color`(Task 1, 3)
- Produces: `Mode(StrEnum)`: `FILL` / `WIRE` / `VIDEO`
- Produces: `render_soup(canvas: MatLike, soup: npt.NDArray[np.float32], mode: Mode, source_bgr: MatLike) -> None`(canvas へ in-place 描画。`source_bgr` は video モードの重心サンプル元 = canvas と同解像度の元フレーム)

- [ ] **Step 1: failing test を書く**

`tests/test_poc5.py` に追記:

```python
from poc5_polytrace import Mode, render_soup


def _full_canvas_soup() -> np.ndarray:
    # キャンバス全面を覆う 2 三角形(正規化座標)
    outer = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float32)
    soup, _ = triangulate_band(
        [PolygonWithHoles(outer=outer, holes=())], band=1, inv_w=0.1, inv_h=0.1, seed_base=0
    )
    return soup


class TestRenderSoup:
    def test_fill_paints_interior(self) -> None:
        canvas = np.zeros((64, 64, 3), dtype=np.uint8)
        source = np.zeros((64, 64, 3), dtype=np.uint8)
        render_soup(canvas, _full_canvas_soup(), Mode.FILL, source)
        assert int(canvas[32, 32].sum()) > 0  # 中央が塗られている

    def test_wire_leaves_interior_black(self) -> None:
        canvas = np.zeros((64, 64, 3), dtype=np.uint8)
        source = np.zeros((64, 64, 3), dtype=np.uint8)
        render_soup(canvas, _full_canvas_soup(), Mode.WIRE, source)
        assert int(canvas.sum()) > 0  # 線は描かれる
        # 対角線・外周から離れた点は塗られない
        assert int(canvas[16, 40].sum()) == 0

    def test_video_uses_source_centroid_color(self) -> None:
        canvas = np.zeros((64, 64, 3), dtype=np.uint8)
        source = np.full((64, 64, 3), 200, dtype=np.uint8)
        soup = _full_canvas_soup()
        render_soup(canvas, soup, Mode.VIDEO, source)
        seed = float(soup[0, 4])
        expected = int(200 * (0.7 + 0.3 * seed))
        assert abs(int(canvas[32, 16, 0]) - expected) <= 1

    def test_empty_soup_is_noop(self) -> None:
        canvas = np.zeros((8, 8, 3), dtype=np.uint8)
        empty = np.empty((0, FLOATS_PER_VERTEX), dtype=np.float32)
        render_soup(canvas, empty, Mode.FILL, canvas.copy())
        assert int(canvas.sum()) == 0
```

- [ ] **Step 2: red を確認**

Run: `uv run pytest tests/test_poc5.py -v -k RenderSoup`
Expected: FAIL — `ImportError: cannot import name 'render_soup'`

- [ ] **Step 3: 実装**

`branching-modeled-state-with-match` skill に従い `match` + `assert_never` で分岐する
(import: `from enum import StrEnum`, `from typing import assert_never`):

```python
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
```

- [ ] **Step 4: green + 品質ゲートを確認**

Run: `uv run pytest tests/test_poc5.py -v && uv run ruff check pocs tests && uv run pyright`
Expected: 全 PASS

- [ ] **Step 5: 描画コストをベンチ(このタスクの検証ポイント)**

三角形数が数千のとき per-triangle の `cv2.fillPoly` ループが 30fps 予算(33ms)に収まるかを確認する:

```bash
uv run python - <<'EOF'
import time
import numpy as np
from pocs.poc5_polytrace import Mode, build_soup, compute_thresholds, render_soup

rng = np.random.default_rng(0)
field = rng.integers(0, 255, (180, 320), dtype=np.uint8)
field = np.asarray(field, dtype=np.uint8)
import cv2
field = cv2.GaussianBlur(field, (31, 31), 0)  # 自然画像相当の輝度分布
thresholds = compute_thresholds(8, 1.0, 0.0, 0.0, 0.0)
soup = build_soup(field, thresholds, tolerance=2.0)
print("triangles:", len(soup) // 3)
canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
source = np.zeros((720, 1280, 3), dtype=np.uint8)
for mode in (Mode.FILL, Mode.WIRE, Mode.VIDEO):
    t0 = time.perf_counter()
    for _ in range(10):
        render_soup(canvas, soup, mode, source)
    print(mode, f"{(time.perf_counter() - t0) / 10 * 1000:.1f} ms")
EOF
```

Expected: 三角形数と mode ごとの ms が出る。**fill/video が 15ms を超える場合**は結果を記録し、
高速化(`cv2.fillPoly` に同色三角形をまとめて渡す、seed 明度の量子化など)を Task 9 の判断材料にする
(このタスクでは最適化しない — まず正しい絵を出す)。

---

### Task 6: 人物ゲート(yolo11n-seg)

**Files:**
- Modify: `pocs/poc5_polytrace.py`
- Modify: `tests/test_poc5.py`

**Interfaces:**
- Consumes: なし(独立)
- Produces: `combine_person_masks(masks: npt.NDArray[np.float32], out_size: tuple[int, int]) -> npt.NDArray[np.uint8]`(masks は (N, mh, mw) の 0-1 float。戻りは out_size=(w, h) の 0/255 uint8)
- Produces: `gate_field(field: npt.NDArray[np.uint8], person_mask: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]`
- Produces: `PersonSegmenter`(`.person_mask(frame_bgr: MatLike, out_size: tuple[int, int]) -> npt.NDArray[np.uint8]`)

unit テストは純関数のみ(モデル DL・推論は preview/live で検証する。テストスイートをオフライン・高速に保つ)。

- [ ] **Step 1: failing test を書く**

`tests/test_poc5.py` に追記:

```python
from poc5_polytrace import combine_person_masks, gate_field


class TestCombinePersonMasks:
    def test_union_of_instances(self) -> None:
        masks = np.zeros((2, 4, 4), dtype=np.float32)
        masks[0, 0:2, 0:2] = 1.0
        masks[1, 2:4, 2:4] = 1.0
        out = combine_person_masks(masks, out_size=(4, 4))
        assert out.dtype == np.uint8
        assert int(out[0, 0]) == 255 and int(out[3, 3]) == 255
        assert int(out[0, 3]) == 0

    def test_resizes_to_out_size(self) -> None:
        masks = np.ones((1, 4, 4), dtype=np.float32)
        assert combine_person_masks(masks, out_size=(8, 6)).shape == (6, 8)

    def test_no_instances_gives_empty_mask(self) -> None:
        masks = np.zeros((0, 4, 4), dtype=np.float32)
        assert int(combine_person_masks(masks, out_size=(4, 4)).sum()) == 0


class TestGateField:
    def test_zeroes_outside_mask(self) -> None:
        field = np.full((4, 4), 200, dtype=np.uint8)
        mask = np.zeros((4, 4), dtype=np.uint8)
        mask[1:3, 1:3] = 255
        gated = gate_field(field, mask)
        assert int(gated[0, 0]) == 0
        assert int(gated[2, 2]) == 200
```

- [ ] **Step 2: red を確認**

Run: `uv run pytest tests/test_poc5.py -v -k "CombinePersonMasks or GateField"`
Expected: FAIL — ImportError

- [ ] **Step 3: 実装**

(import: `from ultralytics import YOLO`)

```python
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
    return cv2.resize(union, (width, height), interpolation=cv2.INTER_NEAREST)


def gate_field(
    field: npt.NDArray[np.uint8], person_mask: npt.NDArray[np.uint8]
) -> npt.NDArray[np.uint8]:
    """輝度フィールドを人物マスクでゲートする(人物外 = 0 → バンド輪郭が体内だけを走る)。"""
    return np.where(person_mask > 0, field, np.uint8(0))


class PersonSegmenter:
    """yolo11n-seg の person セグメンテーション。初回 predict でモデルを自動 DL する。"""

    def __init__(self, model_path: str = SEG_MODEL_PATH) -> None:
        self._model = YOLO(model_path)

    def person_mask(
        self, frame_bgr: MatLike, out_size: tuple[int, int]
    ) -> npt.NDArray[np.uint8]:
        result = self._model.predict(frame_bgr, classes=[PERSON_CLASS_ID], verbose=False)[0]
        if result.masks is None:
            width, height = out_size
            return np.zeros((height, width), dtype=np.uint8)
        masks = result.masks.data.cpu().numpy().astype(np.float32)
        return combine_person_masks(masks, out_size)
```

- [ ] **Step 4: green + 品質ゲートを確認**

Run: `uv run pytest tests/test_poc5.py -v && uv run ruff check pocs tests && uv run pyright`
Expected: 全 PASS

---

### Task 7: フレームパイプライン + preview CLI(静止画検証)

**Files:**
- Modify: `pocs/poc5_polytrace.py`
- Modify: `tests/test_poc5.py`

**Interfaces:**
- Consumes: これまでの全関数
- Produces: `PolytraceParams`(frozen dataclass)
- Produces: `working_size(frame_w: int, frame_h: int, working_width: int) -> tuple[int, int]`
- Produces: `process_frame(frame_bgr: MatLike, params: PolytraceParams, person_mask_work: npt.NDArray[np.uint8] | None, time_sec: float) -> MatLike`
- Produces: CLI サブコマンド `preview`

合成仕様(確定要件 4-5):
- **gate あり**(`person_mask_work is not None`): 出力 = 元フレーム + 人物領域を `#0a0a0a` で不透明フィル + その上にシャード。輝度フィールドは `gate_field` 済みなのでバンドは体内だけを走り、最外バンド輪郭が近似シルエットになる
- **gate なし**: 出力 = 黒キャンバス + シャード(VJ の polytrace 相当)

- [ ] **Step 1: failing test を書く**

`tests/test_poc5.py` に追記:

```python
from poc5_polytrace import PolytraceParams, process_frame, working_size


class TestWorkingSize:
    def test_derives_height_from_aspect(self) -> None:
        assert working_size(1280, 720, 320) == (320, 180)

    def test_rounds_height(self) -> None:
        assert working_size(1880, 1253, 320) == (320, 213)


def _person_like_frame() -> np.ndarray:
    # 暗い背景に明るい縦長領域(人物の代役)
    frame = np.full((90, 160, 3), 20, dtype=np.uint8)
    frame[10:80, 60:100] = (180, 190, 200)
    return frame


class TestProcessFrame:
    def test_gated_output_covers_person_region(self) -> None:
        frame = _person_like_frame()
        params = PolytraceParams(mode=Mode.FILL, gate_to_persons=True)
        work_w, work_h = working_size(160, 90, params.working_width)
        mask = np.zeros((work_h, work_w), dtype=np.uint8)
        # 人物領域(フレーム比率と同じ場所)をマスクに設定
        mask[
            int(10 / 90 * work_h) : int(80 / 90 * work_h),
            int(60 / 160 * work_w) : int(100 / 160 * work_w),
        ] = 255
        out = process_frame(frame, params, person_mask_work=mask, time_sec=0.0)
        # 人物中央の画素は元の色(180,190,200)から変わっている(フィル or シャード)
        assert not np.array_equal(out[45, 80], frame[45, 80])
        # 背景は素通し
        np.testing.assert_array_equal(out[5, 5], frame[5, 5])

    def test_ungated_output_has_black_background(self) -> None:
        frame = _person_like_frame()
        params = PolytraceParams(mode=Mode.FILL, gate_to_persons=False)
        out = process_frame(frame, params, person_mask_work=None, time_sec=0.0)
        assert out.shape == frame.shape
        # 暗部(バンドしきい値未満)はシャードが無く黒
        assert int(out[5, 5].sum()) == 0
```

- [ ] **Step 2: red を確認**

Run: `uv run pytest tests/test_poc5.py -v -k "WorkingSize or ProcessFrame"`
Expected: FAIL — ImportError

- [ ] **Step 3: 実装**

```python
COLOR_FILL_BGR: ColorBGR = (10, 10, 10)  # #0a0a0a — PoC4 と同じ不透明センサーフィル

DEFAULT_BANDS = 8
DEFAULT_SPREAD = 1.0
DEFAULT_LFO_RATE = 0.98   # Genovese の採用値
DEFAULT_LFO_DEPTH = 0.21  # Genovese の採用値
DEFAULT_TOLERANCE = 2.0
DEFAULT_WORKING_WIDTH = 320


@dataclass(frozen=True)
class PolytraceParams:
    bands: int = DEFAULT_BANDS
    spread: float = DEFAULT_SPREAD
    lfo_rate: float = DEFAULT_LFO_RATE
    lfo_depth: float = DEFAULT_LFO_DEPTH
    tolerance: float = DEFAULT_TOLERANCE
    mode: Mode = Mode.FILL
    working_width: int = DEFAULT_WORKING_WIDTH
    gate_to_persons: bool = True
    explode: float = 0.0
    rotate: float = 0.0
    jitter: float = 0.0


def working_size(frame_w: int, frame_h: int, working_width: int) -> tuple[int, int]:
    return working_width, round(working_width * frame_h / frame_w)


def process_frame(
    frame_bgr: MatLike,
    params: PolytraceParams,
    person_mask_work: npt.NDArray[np.uint8] | None,
    time_sec: float,
) -> MatLike:
    frame_h, frame_w = frame_bgr.shape[:2]
    work_w, work_h = working_size(frame_w, frame_h, params.working_width)
    small = cv2.resize(frame_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
    field = to_luminance(small)
    if person_mask_work is not None:
        field = gate_field(field, person_mask_work)
    thresholds = compute_thresholds(
        params.bands, params.spread, params.lfo_rate, params.lfo_depth, time_sec
    )
    soup = build_soup(field, thresholds, params.tolerance)
    soup = apply_shatter(soup, time_sec, params.explode, params.rotate, params.jitter)

    if person_mask_work is None:
        canvas = np.zeros_like(frame_bgr)
    else:
        canvas = frame_bgr.copy()
        mask_full = cv2.resize(
            person_mask_work, (frame_w, frame_h), interpolation=cv2.INTER_NEAREST
        )
        canvas[mask_full > 0] = COLOR_FILL_BGR
    render_soup(canvas, soup, params.mode, frame_bgr)
    return canvas
```

- [ ] **Step 4: green + 品質ゲートを確認**

Run: `uv run pytest tests/test_poc5.py -v && uv run ruff check pocs tests && uv run pyright`
Expected: 全 PASS

- [ ] **Step 5: preview CLI を実装**

`pocs/poc5_polytrace.py` 末尾に追記(argparse。テスト対象外の I/O 殻なので unit テストは書かない):

```python
def _parse_mode(value: str) -> Mode:
    return Mode(value)


def _run_preview(args: argparse.Namespace) -> int:
    frame = cv2.imread(args.image)
    if frame is None:
        print(f"failed to read image: {args.image}", file=sys.stderr)
        return 1
    params = PolytraceParams(
        bands=args.bands,
        spread=args.spread,
        lfo_rate=0.0,  # 静止画は時間依存を切って再現性を持たせる
        lfo_depth=0.0,
        tolerance=args.tolerance,
        mode=_parse_mode(args.mode),
        working_width=args.working_width,
        gate_to_persons=args.gate,
        explode=args.explode,
        rotate=args.rotate,
        jitter=args.jitter,
    )
    mask: npt.NDArray[np.uint8] | None = None
    if args.gate:
        frame_h, frame_w = frame.shape[:2]
        segmenter = PersonSegmenter()
        mask = segmenter.person_mask(
            frame, working_size(frame_w, frame_h, params.working_width)
        )
    out = process_frame(frame, params, mask, time_sec=args.time)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, out)
    print(f"wrote {args.out}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PoC 5: PolyTrace FX")
    sub = parser.add_subparsers(dest="command", required=True)

    preview = sub.add_parser("preview", help="静止画にエフェクトを適用して書き出す")
    preview.add_argument("--image", required=True)
    preview.add_argument("--out", required=True)
    preview.add_argument("--mode", choices=[m.value for m in Mode], default=Mode.FILL.value)
    preview.add_argument("--bands", type=int, default=DEFAULT_BANDS)
    preview.add_argument("--spread", type=float, default=DEFAULT_SPREAD)
    preview.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    preview.add_argument("--working-width", type=int, default=DEFAULT_WORKING_WIDTH)
    preview.add_argument("--time", type=float, default=0.0, help="shatter 用の時刻(秒)")
    preview.add_argument("--explode", type=float, default=0.0)
    preview.add_argument("--rotate", type=float, default=0.0)
    preview.add_argument("--jitter", type=float, default=0.0)
    gate = preview.add_mutually_exclusive_group()
    gate.add_argument("--gate", dest="gate", action="store_true", default=True)
    gate.add_argument("--no-gate", dest="gate", action="store_false")
    preview.set_defaults(func=_run_preview)
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    result = args.func(args)
    if not isinstance(result, int):
        return 1
    return result


if __name__ == "__main__":
    sys.exit(main())
```

必要 import を先頭に追加: `import argparse`, `import sys`, `from pathlib import Path`。

- [ ] **Step 6: 実画像で preview を確認**

```bash
uv run python pocs/poc5_polytrace.py preview \
  --image assets/pexels/pexels_3758052.jpeg \
  --out assets/previews/poc5_fill_gate.png --mode fill --gate
uv run python pocs/poc5_polytrace.py preview \
  --image assets/pexels/pexels_3758052.jpeg \
  --out assets/previews/poc5_fill_nogate.png --mode fill --no-gate
```

Expected: 2 ファイルが生成される。gate 版は背景が写真のままで人物 4 人がシャード化、
no-gate 版は全面シャード。生成画像を Read tool で目視確認する。

---

### Task 8: live モード(camera → Syphon)+ FPS 計測

**Files:**
- Modify: `pocs/poc5_polytrace.py`
- 参照(変更しない): `src/web_cam_mask/core/`(capture / sink / frames)

**Interfaces:**
- Consumes: `web_cam_mask.core` の `open_camera` / `read_frame` / `release_source` / `create_sink` / `bgr_to_rgba` / `FpsMeter`、および `FrameReady` / `ReadFailed` / `EndOfStream` / `CameraSource` / `SyphonSink` / `UnsupportedPlatform` union
- Produces: CLI サブコマンド `live`

PoC1/4 の教訓(memory 済み)を踏襲する: Syphon は Cocoa run loop の pump が必要
(core.sink がやってくれる場合はそのまま。やっていなければ poc4 の live ループの pump 呼び出しを踏襲)。
検出とエフェクトは**直列**でよい(スレッド化は Phase 1 の pipeline 課題。PoC はまず実測)。

- [ ] **Step 1: live ループを実装**

```python
MAX_CONSECUTIVE_READ_FAILURES = 30
SYPHON_SERVER_NAME = "web-cam-mask-poc5"


def _run_live(args: argparse.Namespace) -> int:
    from web_cam_mask.core import (
        CameraOpenFailed,
        CameraSource,
        EndOfStream,
        FpsMeter,
        FrameReady,
        ReadFailed,
        UnsupportedPlatform,
        bgr_to_rgba,
        create_sink,
        open_camera,
        read_frame,
        release_source,
    )

    opened = open_camera(args.camera)
    match opened:
        case CameraOpenFailed(reason=reason):
            print(f"camera open failed: {reason}", file=sys.stderr)
            return 1
        case CameraSource() as source:
            pass
        case _ as unreachable:
            assert_never(unreachable)

    sink_result = create_sink(SYPHON_SERVER_NAME, sys.platform)
    match sink_result:
        case UnsupportedPlatform(platform=platform):
            print(f"unsupported platform: {platform}", file=sys.stderr)
            release_source(source)
            return 1
        case _:
            sink = sink_result

    params = PolytraceParams(
        mode=_parse_mode(args.mode),
        gate_to_persons=args.gate,
        explode=args.explode,
        rotate=args.rotate,
        jitter=args.jitter,
    )
    segmenter = PersonSegmenter() if args.gate else None
    meter = FpsMeter()
    started = time.monotonic()
    failures = 0
    seg_ms_total = 0.0
    fx_ms_total = 0.0
    frames = 0

    while time.monotonic() - started < args.duration:
        frame_read = read_frame(source)
        match frame_read:
            case ReadFailed():
                failures += 1
                if failures >= MAX_CONSECUTIVE_READ_FAILURES:
                    print("too many consecutive read failures", file=sys.stderr)
                    break
                continue
            case EndOfStream():
                break
            case FrameReady(frame=frame):
                failures = 0
            case _ as unreachable:
                assert_never(unreachable)

        now = time.monotonic() - started
        mask: npt.NDArray[np.uint8] | None = None
        if segmenter is not None:
            t0 = time.perf_counter()
            frame_h, frame_w = frame.shape[:2]
            mask = segmenter.person_mask(
                frame, working_size(frame_w, frame_h, params.working_width)
            )
            seg_ms_total += (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        out = process_frame(frame, params, mask, time_sec=now)
        fx_ms_total += (time.perf_counter() - t0) * 1000.0

        sink.publish(bgr_to_rgba(out))
        meter.tick()
        frames += 1

    release_source(source)
    summary = meter.summary()
    if frames > 0:
        print(
            f"frames={frames} fps={summary.fps:.1f} "
            f"seg={seg_ms_total / frames:.1f}ms fx={fx_ms_total / frames:.1f}ms"
        )
    return 0
```

注意: `create_sink` / `FpsMeter` / `sink.publish` の正確なシグネチャは
`src/web_cam_mask/core/sink.py` / `frames.py` を読んで合わせること(上記は
core の `__init__.py` の公開名から書いた見込みコード。**実装時に必ず core を読む**)。
run loop pump が core に無い場合は `pocs/poc4_wired_mask.py` の live ループの pump を踏襲する。

`_build_parser()` に live サブコマンドを追加:

```python
    live = sub.add_parser("live", help="カメラ → polytrace → Syphon 出力")
    live.add_argument("--camera", type=int, default=0)
    live.add_argument("--mode", choices=[m.value for m in Mode], default=Mode.FILL.value)
    live.add_argument("--duration", type=float, default=30.0)
    live.add_argument("--explode", type=float, default=0.0)
    live.add_argument("--rotate", type=float, default=0.0)
    live.add_argument("--jitter", type=float, default=0.0)
    live_gate = live.add_mutually_exclusive_group()
    live_gate.add_argument("--gate", dest="gate", action="store_true", default=True)
    live_gate.add_argument("--no-gate", dest="gate", action="store_false")
    live.set_defaults(func=_run_live)
```

`import time` を先頭に追加。

- [ ] **Step 2: 品質ゲート**

Run: `uv run pytest && uv run ruff check pocs tests && uv run pyright`
Expected: 既存 124+ テスト含め全 PASS

- [ ] **Step 3: live 実測**

```bash
uv run python pocs/poc5_polytrace.py live --camera 0 --mode fill --duration 30
```

Expected: `frames=N fps=X seg=Yms fx=Zms` が出力される。判定基準:
- **fps >= 15**: PoC 成立(PoC4 と同水準。30fps 化は Phase 1 のスレッド化で扱う)
- **fps < 15**: seg / fx どちらがボトルネックかを記録し、working_width 240 / tolerance 4 で再計測

---

### Task 9: 検証マトリクス + shatter プレビュー + difit review

**Files:**
- Create: `assets/previews/poc5_*.png`(生成物、.gitignore 済み)

- [ ] **Step 1: プレビューマトリクスを生成**

3 モード × gate 有無 × 2 画像:

```bash
for img in pexels_3758052 pexels_15286995; do
  for mode in fill wire video; do
    uv run python pocs/poc5_polytrace.py preview \
      --image assets/pexels/${img}.jpeg \
      --out assets/previews/poc5_${img}_${mode}_gate.png --mode ${mode} --gate
    uv run python pocs/poc5_polytrace.py preview \
      --image assets/pexels/${img}.jpeg \
      --out assets/previews/poc5_${img}_${mode}_nogate.png --mode ${mode} --no-gate
  done
done
```

(注: `pexels_3758052` の拡張子は `.jpeg`。`assets/pexels/` の実ファイル名に合わせること)

- [ ] **Step 2: shatter の効果確認**

```bash
uv run python pocs/poc5_polytrace.py preview \
  --image assets/pexels/pexels_3758052.jpeg \
  --out assets/previews/poc5_shatter.png --mode fill --gate \
  --time 1.5 --explode 0.08 --rotate 1.0 --jitter 0.5
```

Expected: シャードが飛散・回転した画像。三角形が重心まわりに回り、seed 方向へ散っている。

- [ ] **Step 3: identity 漏れチェック(PoC4 の教訓)**

生成した preview を Read tool で目視し、以下を確認して結果を記録する:
- `video` モード(gate あり)で人物の顔が判別できないか — 働き解像度 320 の三角形フラット
  シェードで十分壊れているか。**顔が判別できる場合は working_width 160 で再生成して比較**
- `fill` / `wire` モードで最外バンド輪郭(≒シルエット)以上の情報が漏れていないか

- [ ] **Step 4: 全品質ゲート**

Run: `uv run pytest && uv run ruff check pocs tests && uv run pyright`
Expected: 全 PASS

- [ ] **Step 5: difit でステークホルダー review 依頼**

```bash
pnpm dlx difit HEAD
```

review 観点として提示するもの:
- プレビューマトリクス(モード × gate)と shatter プレビュー
- live 実測の fps / seg / fx 内訳
- identity 漏れチェックの結果と推奨デフォルト(mode / working_width)
- core 統合時の設計メモ(検出スレッド分離、few-shot 顔認識との紐付け = 顔 bbox ⊆ 人物マスク)

**commit は review 承認後**(勝手に commit しない)。

---

## Self-Review 結果

- スコープ確認: 確定要件 1-5 は Task 1(依存)/ 6(全身検出・ゲート)/ 4(shatter)/ 7(両対応フラグ + 不透明フィル)/ 9(検証)でカバー。motion / Mix / trail はスコープ外と明記
- 型整合: `Mode` / `PolytraceParams` / soup (N,6) float32 / `person_mask` uint8 0-255 / `out_size=(w,h)` の規約を全タスクで統一済み
- 既知の見込みコード: Task 8 の core API 呼び出し(`create_sink` / `FpsMeter` / `sink.publish`)は実装時に core を読んで合わせる指示を明記済み(プレースホルダではなく検証手順つきの下書き)
