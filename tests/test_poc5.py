import math

import numpy as np
import pytest
from poc5_polytrace import (
    PALETTE_BGR,
    PolygonWithHoles,
    band_polygons,
    compute_thresholds,
    fill_color,
    seed_of,
    to_luminance,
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
        shifted = compute_thresholds(
            bands=1, spread=1.0, lfo_rate=1.0, lfo_depth=0.5, time_sec=0.25
        )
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
        polys: list[PolygonWithHoles] = band_polygons(
            _square_field(), threshold=100.0, tolerance=1.0
        )
        assert len(polys) == 1
        assert polys[0].holes == ()
        assert len(polys[0].outer) >= 4

    def test_square_with_hole_yields_one_polygon_one_hole(self) -> None:
        field = _square_field()
        field[16:24, 16:24] = 0  # 中央に穴
        polys: list[PolygonWithHoles] = band_polygons(field, threshold=100.0, tolerance=1.0)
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
