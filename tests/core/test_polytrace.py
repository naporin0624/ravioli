import math

import numpy as np
import pytest

from ravioli.core.effects.polytrace import (
    FILL_QUANTIZE_LEVELS,
    FLOATS_PER_VERTEX,
    PALETTE_BGR,
    Mode,
    PolygonWithHoles,
    PolytraceParams,
    PolytraceState,
    SeedSource,
    apply_shatter,
    band_polygons,
    build_soup,
    compute_thresholds,
    fill_color,
    fill_color_quantized,
    gate_field,
    process_frame,
    quantize_seed,
    render_soup,
    seed_of,
    seeds_at,
    smooth_field,
    to_luminance,
    triangle_seeds,
    triangulate_band,
    video_color,
    working_size,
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

    def test_zero_depth_is_time_invariant(self) -> None:
        a = compute_thresholds(bands=3, spread=1.0, lfo_rate=0.98, lfo_depth=0.0, time_sec=0.0)
        b = compute_thresholds(bands=3, spread=1.0, lfo_rate=0.98, lfo_depth=0.0, time_sec=12.34)
        assert a == b


class TestSeedsAt:
    def test_deterministic(self) -> None:
        c = np.array([[5.3, 7.8]], dtype=np.float32)
        np.testing.assert_array_equal(seeds_at(c), seeds_at(c.copy()))

    def test_in_unit_range(self) -> None:
        rng = np.random.default_rng(7)
        c = (rng.random((500, 2)) * 200.0).astype(np.float32)
        s = seeds_at(c)
        assert bool(np.all(s >= 0.0)) and bool(np.all(s < 1.0))

    def test_matches_hash_formula(self) -> None:
        c = np.array([[12.9, 34.2]], dtype=np.float32)
        raw = math.sin(12.0 * 127.1 + 34.0 * 311.7) * 43758.5453
        assert float(seeds_at(c)[0]) == pytest.approx(raw - math.floor(raw))

    def test_same_cell_perturbation_keeps_seed(self) -> None:
        a = np.array([[10.1, 20.1]], dtype=np.float32)
        b = np.array([[10.9, 20.9]], dtype=np.float32)
        np.testing.assert_array_equal(seeds_at(a), seeds_at(b))

    def test_different_cells_differ(self) -> None:
        a = np.array([[10.5, 20.5]], dtype=np.float32)
        b = np.array([[11.5, 20.5]], dtype=np.float32)
        assert float(seeds_at(a)[0]) != float(seeds_at(b)[0])

    def test_zero_seed_matches_base_formula(self) -> None:
        c = np.array([[12.9, 34.2]], dtype=np.float32)
        np.testing.assert_array_equal(seeds_at(c), seeds_at(c, seed=0))

    def test_seed_changes_pattern(self) -> None:
        c = np.array([[12.9, 34.2]], dtype=np.float32)
        assert float(seeds_at(c, seed=1)[0]) != float(seeds_at(c, seed=0)[0])

    def test_same_seed_reproduces(self) -> None:
        c = np.array([[3.3, 8.8]], dtype=np.float32)
        np.testing.assert_array_equal(seeds_at(c, seed=42), seeds_at(c, seed=42))


class TestSeedOf:
    def test_deterministic(self) -> None:
        assert seed_of(42) == seed_of(42)

    def test_in_unit_range(self) -> None:
        assert all(0.0 <= seed_of(i) < 1.0 for i in range(1000))

    def test_matches_demo_formula(self) -> None:
        s = math.sin(7 * 127.1 + 311.7) * 43758.5453
        assert seed_of(7) == pytest.approx(s - math.floor(s))


class TestTriangleSeeds:
    def test_index_source_matches_seed_of(self) -> None:
        c = np.zeros((3, 2), dtype=np.float32)
        got = triangle_seeds(SeedSource.INDEX, c, start_index=10, seed=0)
        expected = np.array([seed_of(10 + t) for t in range(3)], dtype=np.float32)
        np.testing.assert_array_equal(got, expected)

    def test_index_source_applies_seed_offset(self) -> None:
        c = np.zeros((2, 2), dtype=np.float32)
        got = triangle_seeds(SeedSource.INDEX, c, start_index=0, seed=5)
        expected = np.array([seed_of(5), seed_of(6)], dtype=np.float32)
        np.testing.assert_array_equal(got, expected)

    def test_position_source_matches_seeds_at(self) -> None:
        c = np.array([[12.9, 34.2], [3.3, 8.8]], dtype=np.float32)
        np.testing.assert_array_equal(
            triangle_seeds(SeedSource.POSITION, c, start_index=99, seed=42),
            seeds_at(c, seed=42),
        )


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

    def test_shade_zero_makes_fill_uniform(self) -> None:
        assert fill_color(0, 0.1, shade=0.0) == fill_color(0, 0.9, shade=0.0)
        assert fill_color(0, 0.5, shade=0.0) == PALETTE_BGR[0]

    def test_shade_one_matches_legacy_fill(self) -> None:
        b, g, r = PALETTE_BGR[0]
        expected = (int(b * 0.875), int(g * 0.875), int(r * 0.875))
        assert fill_color(0, 0.5, shade=1.0) == expected

    def test_shade_zero_makes_video_uniform(self) -> None:
        assert video_color((100, 150, 200), 0.1, shade=0.0) == (100, 150, 200)

    def test_half_shade_narrows_video_span(self) -> None:
        dark = video_color((100, 100, 100), 0.0, shade=0.5)
        light = video_color((100, 100, 100), 1.0, shade=0.5)
        assert dark == (85, 85, 85)  # 1 - 0.3*0.5*(1-0) = 0.85
        assert light == (100, 100, 100)


class TestQuantizeSeed:
    def test_bounded_to_unit_range(self) -> None:
        for seed in (0.0, 0.25, 0.5, 0.75, 0.999):
            assert 0.0 <= quantize_seed(seed) < 1.0

    def test_nearby_seeds_in_same_level_collapse_to_same_value(self) -> None:
        # 同じ 1/16 バケット内の seed は同じ代表値に丸められる
        assert quantize_seed(0.10) == quantize_seed(0.12)

    def test_far_seeds_land_in_different_levels(self) -> None:
        assert quantize_seed(0.05) != quantize_seed(0.95)


class TestFillColorQuantized:
    def test_takes_at_most_sixteen_distinct_levels(self) -> None:
        # fillPoly/polylines のグループ化根拠: 同一 band 内の量子化色は
        # FILL_QUANTIZE_LEVELS 段階を超えない
        colors = {fill_color_quantized(band=3, seed=s) for s in np.linspace(0.0, 0.999, 500)}
        assert len(colors) <= FILL_QUANTIZE_LEVELS

    def test_hue_ratio_matches_unquantized_palette(self) -> None:
        # 量子化は明度(_scale_color の factor)だけを丸め、band の色相(BGR 比率)は
        # 変えない — 色味維持のステークホルダー決定を壊さないことの単体テスト
        band = 4
        base = PALETTE_BGR[band]
        for seed in (0.05, 0.4, 0.65, 0.95):
            color = fill_color_quantized(band, seed)
            factors = [c / b for c, b in zip(color, base, strict=True) if b != 0]
            assert max(factors) - min(factors) < 0.02  # int() 丸め誤差のみ許容

    def test_equals_fill_color_at_quantized_seed(self) -> None:
        seed = 0.42
        assert fill_color_quantized(band=2, seed=seed) == fill_color(2, quantize_seed(seed))


class TestVideoColorNotQuantized:
    def test_video_color_keeps_continuous_seed_resolution(self) -> None:
        # video モードの重心色は量子化の対象外(色味維持の決定) — 16 段階を
        # はるかに超える distinct 値が出ることで「量子化していない」ことを示す
        colors = {video_color((100, 150, 200), seed=s) for s in np.linspace(0.0, 0.999, 200)}
        assert len(colors) > FILL_QUANTIZE_LEVELS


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


def _square_poly(size: float = 10.0) -> PolygonWithHoles:
    outer = np.array([[0, 0], [size, 0], [size, size], [0, size]], dtype=np.float32)
    return PolygonWithHoles(outer=outer, holes=())


class TestTriangulateBand:
    def test_square_yields_two_triangles(self) -> None:
        soup, tri_count = triangulate_band([_square_poly()], band=2, inv_w=0.1, inv_h=0.1)
        assert soup.shape == (6, FLOATS_PER_VERTEX)
        assert tri_count == 2

    def test_vertex_layout_and_normalization(self) -> None:
        soup, _tri_count = triangulate_band([_square_poly(10.0)], band=3, inv_w=0.1, inv_h=0.1)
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
        soup, tri_count = triangulate_band([poly], band=0, inv_w=1 / 30, inv_h=1 / 30)
        assert tri_count > 2  # 穴なしなら 2。穴があるとリング状に分割される
        # どの三角形の重心も穴の内側に落ちない
        centroids = soup[::3, 2:4] * 30.0
        inside_hole = (
            (centroids[:, 0] > 10)
            & (centroids[:, 0] < 20)
            & (centroids[:, 1] > 10)
            & (centroids[:, 1] < 20)
        )
        assert not inside_hole.any()

    def test_position_source_ignores_other_polygons(self) -> None:
        # position モードの退行防止: 前に別ポリゴンがあっても同じ場所の三角形は同じ seed
        alone, _alone_count = triangulate_band(
            [_square_poly()], band=0, inv_w=0.1, inv_h=0.1, source=SeedSource.POSITION
        )
        far = PolygonWithHoles(
            outer=np.array([[50, 50], [60, 50], [60, 60], [50, 60]], dtype=np.float32),
            holes=(),
        )
        with_filler, _filler_count = triangulate_band(
            [far, _square_poly()], band=0, inv_w=0.1, inv_h=0.1, source=SeedSource.POSITION
        )
        alone_tris = alone.reshape(-1, 3, FLOATS_PER_VERTEX)
        both_tris = with_filler.reshape(-1, 3, FLOATS_PER_VERTEX)
        # filler の三角形の後ろに square の三角形が続く。triangulate_band はポリゴンを
        # 順に処理するため、square の三角形は単独時と同じ順序で並ぶ — 要素ごとに一致
        np.testing.assert_array_equal(both_tris[-len(alone_tris) :, 0, 4], alone_tris[:, 0, 4])

    def test_default_index_seeds_shift_with_filler(self) -> None:
        # デフォルト(INDEX)は通し番号 seed: 前に別ポリゴンが入ると後続の seed 列が
        # ズレる。このズレ自体が INDEX の仕様(従来挙動の保存)であり、意図的に assert する
        alone, alone_count = triangulate_band([_square_poly()], band=0, inv_w=0.1, inv_h=0.1)
        far = PolygonWithHoles(
            outer=np.array([[50, 50], [60, 50], [60, 60], [50, 60]], dtype=np.float32),
            holes=(),
        )
        with_filler, _ = triangulate_band([far, _square_poly()], band=0, inv_w=0.1, inv_h=0.1)
        alone_tris = alone.reshape(-1, 3, FLOATS_PER_VERTEX)
        both_tris = with_filler.reshape(-1, 3, FLOATS_PER_VERTEX)
        expected = np.array([seed_of(t) for t in range(alone_count)], dtype=np.float32)
        np.testing.assert_array_equal(alone_tris[:, 0, 4], expected)
        assert not np.array_equal(both_tris[-len(alone_tris) :, 0, 4], alone_tris[:, 0, 4])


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


def _sample_soup() -> np.ndarray:
    soup, _tri_count = triangulate_band([_square_poly(10.0)], band=0, inv_w=0.1, inv_h=0.1)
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


def _full_canvas_soup() -> np.ndarray:
    # キャンバス全面を覆う 2 三角形(正規化座標)
    outer = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float32)
    soup, _tri_count = triangulate_band(
        [PolygonWithHoles(outer=outer, holes=())], band=1, inv_w=0.1, inv_h=0.1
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


class TestGateField:
    def test_zeroes_outside_mask(self) -> None:
        field = np.full((4, 4), 200, dtype=np.uint8)
        mask = np.zeros((4, 4), dtype=np.uint8)
        mask[1:3, 1:3] = 255
        gated = gate_field(field, mask)
        assert int(gated[0, 0]) == 0
        assert int(gated[2, 2]) == 200


class TestSmoothField:
    def test_zero_smooth_is_identity_and_stateless(self) -> None:
        field = np.arange(12, dtype=np.uint8).reshape(3, 4)
        out, acc = smooth_field(field, prev=None, smooth=0.0)
        assert out is field
        assert acc is None

    def test_first_frame_seeds_accumulator(self) -> None:
        field = np.full((3, 4), 200, dtype=np.uint8)
        out, acc = smooth_field(field, prev=None, smooth=0.8)
        assert acc is not None
        np.testing.assert_array_equal(out, field)
        assert acc.dtype == np.float32

    def test_smoothing_damps_frame_to_frame_noise(self) -> None:
        rng = np.random.default_rng(42)
        base = np.full((20, 20), 128.0, dtype=np.float32)
        noisy_a = (base + rng.normal(0.0, 20.0, base.shape)).clip(0, 255).astype(np.uint8)
        noisy_b = (base + rng.normal(0.0, 20.0, base.shape)).clip(0, 255).astype(np.uint8)
        raw_diff = np.abs(noisy_b.astype(np.int32) - noisy_a.astype(np.int32)).mean()
        out_a, acc = smooth_field(noisy_a, prev=None, smooth=0.8)
        out_b, _acc = smooth_field(noisy_b, prev=acc, smooth=0.8)
        smoothed_diff = np.abs(out_b.astype(np.int32) - out_a.astype(np.int32)).mean()
        assert smoothed_diff < raw_diff * 0.5

    def test_shape_mismatch_resets_accumulator(self) -> None:
        prev = np.full((10, 10), 50.0, dtype=np.float32)
        field = np.full((20, 20), 200, dtype=np.uint8)
        out, acc = smooth_field(field, prev=prev, smooth=0.8)
        # 旧サイズの累積は捨てて新フィールドから再スタート
        np.testing.assert_array_equal(out, field)
        assert acc is not None and acc.shape == (20, 20)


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
        params = PolytraceParams(mode=Mode.FILL)
        work_w, work_h = working_size(160, 90, params.working_width)
        mask = np.zeros((work_h, work_w), dtype=np.uint8)
        # 人物領域(フレーム比率と同じ場所)をマスクに設定
        mask[
            int(10 / 90 * work_h) : int(80 / 90 * work_h),
            int(60 / 160 * work_w) : int(100 / 160 * work_w),
        ] = 255
        out, triangle_count, _state = process_frame(
            frame, params, person_mask_work=mask, time_sec=0.0, state=PolytraceState()
        )
        # 人物中央の画素は元の色(180,190,200)から変わっている(フィル or シャード)
        assert not np.array_equal(out[45, 80], frame[45, 80])
        # 背景は素通し
        np.testing.assert_array_equal(out[5, 5], frame[5, 5])
        assert triangle_count > 0

    def test_ungated_output_has_black_background(self) -> None:
        frame = _person_like_frame()
        params = PolytraceParams(mode=Mode.FILL)
        out, _triangle_count, _state = process_frame(
            frame, params, person_mask_work=None, time_sec=0.0, state=PolytraceState()
        )
        assert out.shape == frame.shape
        # 暗部(バンドしきい値未満)はシャードが無く黒
        assert int(out[5, 5].sum()) == 0

    def test_returns_state_with_rebuilt_soup(self) -> None:
        frame = _person_like_frame()
        params = PolytraceParams(mode=Mode.FILL)
        out, triangle_count, state = process_frame(
            frame, params, person_mask_work=None, time_sec=0.0, state=PolytraceState()
        )
        assert isinstance(state, PolytraceState)
        # デフォルト(effect_fps=0)では毎回再構築し、その soup を state に保持する
        assert state.held_soup is not None
        assert len(state.held_soup) == triangle_count * 3

    def test_smooth_accumulator_threads_through_state(self) -> None:
        frame = _person_like_frame()
        params = PolytraceParams(mode=Mode.FILL, smooth=0.8)
        _out, _tris, s1 = process_frame(
            frame, params, person_mask_work=None, time_sec=0.0, state=PolytraceState()
        )
        assert s1.smoothed_field is not None
        brighter = np.clip(frame.astype(np.int32) + 40, 0, 255).astype(np.uint8)
        _out, _tris, s2 = process_frame(
            brighter, params, person_mask_work=None, time_sec=0.1, state=s1
        )
        assert s2.smoothed_field is not None
        assert not np.array_equal(s2.smoothed_field, s1.smoothed_field)


class TestProcessFrameEffectFps:
    def _run(
        self, time_sec: float, state: PolytraceState, effect_fps: float = 5.0
    ) -> tuple[int, PolytraceState]:
        frame = _person_like_frame()
        params = PolytraceParams(mode=Mode.FILL, effect_fps=effect_fps)
        _out, triangle_count, new_state = process_frame(
            frame, params, person_mask_work=None, time_sec=time_sec, state=state
        )
        return triangle_count, new_state

    def test_holds_soup_between_ticks(self) -> None:
        # effect_fps=5 → interval 0.2s。0.05s 後はまだ tick 前なので同一 soup を保持
        _tris, s1 = self._run(time_sec=0.0, state=PolytraceState())
        _tris, s2 = self._run(time_sec=0.05, state=s1)
        assert s2.held_soup is s1.held_soup

    def test_rebuilds_at_tick(self) -> None:
        _tris, s1 = self._run(time_sec=0.0, state=PolytraceState())
        _tris, s2 = self._run(time_sec=0.25, state=s1)
        assert s2.held_soup is not s1.held_soup
        assert s2.next_effect_tick > s1.next_effect_tick

    def test_effect_fps_zero_rebuilds_every_call(self) -> None:
        _tris, s1 = self._run(time_sec=0.0, state=PolytraceState(), effect_fps=0.0)
        _tris, s2 = self._run(time_sec=0.001, state=s1, effect_fps=0.0)
        assert s2.held_soup is not s1.held_soup

    def test_triangle_count_comes_from_held_soup(self) -> None:
        tris1, s1 = self._run(time_sec=0.0, state=PolytraceState())
        tris2, s2 = self._run(time_sec=0.05, state=s1)
        assert s1.held_soup is not None
        assert tris2 == tris1 == len(s1.held_soup) // 3

    def test_long_stall_does_not_burst(self) -> None:
        # 大幅遅延後も next_effect_tick は現在時刻の 1 interval 以内に留まり、
        # 以降の tick が間隔ゼロで連続再構築(バースト)しない
        _tris, s1 = self._run(time_sec=0.0, state=PolytraceState())
        _tris, s2 = self._run(time_sec=10.0, state=s1)
        assert s2.next_effect_tick >= 10.0 - 0.2
