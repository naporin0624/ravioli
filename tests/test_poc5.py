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
