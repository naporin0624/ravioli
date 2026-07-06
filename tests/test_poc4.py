import numpy as np
import poc4_wired_mask
import pytest
from poc2_face_detection import DetectedFace
from poc4_wired_mask import (
    ECHO_MAX_LEN,
    RDP_EPSILON_NORM,
    WIRE_MAX_DISTANCE_NORM,
    EchoTrail,
    Variant,
    apply_variant_to_face,
    box_centroid,
    echo_alpha,
    expand_box,
    head_ellipse_geometry,
    jittered_contour,
    match_faces_to_tracks,
    normalized_distance,
    pixelate_dims,
    rdp_epsilon_px,
    rounded_rect_corner_centers,
    scanline_factor,
    select_wire_segments,
    should_snapshot_frame,
    wire_alpha,
    wire_strength,
)


class TestShouldSnapshotFrame:
    def test_frame_zero_is_due(self) -> None:
        assert should_snapshot_frame(0, interval_frames=3) is True

    def test_every_third_frame_is_due(self) -> None:
        assert should_snapshot_frame(3, interval_frames=3) is True
        assert should_snapshot_frame(6, interval_frames=3) is True

    def test_other_frames_are_not_due(self) -> None:
        assert should_snapshot_frame(1, interval_frames=3) is False
        assert should_snapshot_frame(2, interval_frames=3) is False
        assert should_snapshot_frame(4, interval_frames=3) is False


class TestEchoAlpha:
    def test_oldest_of_three_gets_quarter_share(self) -> None:
        assert echo_alpha(0, count=3) == pytest.approx((1 / 4) * (110 / 255))

    def test_newest_of_three_gets_full_share(self) -> None:
        assert echo_alpha(2, count=3) == pytest.approx((3 / 4) * (110 / 255))

    def test_alpha_never_reaches_max(self) -> None:
        # (count)/(count+1) < 1 for any finite count, so alpha stays under the 110/255 ceiling.
        assert echo_alpha(9, count=10) < 110 / 255


class TestEchoTrail:
    def test_empty_trail_has_no_echoes(self) -> None:
        trail = EchoTrail(maxlen=10)
        assert trail.echoes() == []

    def test_maxlen_evicts_oldest(self) -> None:
        trail = EchoTrail(maxlen=ECHO_MAX_LEN)
        for i in range(ECHO_MAX_LEN + 2):
            trail.push(((i, i),))
        assert len(trail) == ECHO_MAX_LEN
        oldest_contour, _ = trail.echoes()[0]
        assert oldest_contour == ((2, 2),)  # frames 0 and 1 were evicted

    def test_echoes_are_oldest_first_with_increasing_alpha(self) -> None:
        trail = EchoTrail(maxlen=10)
        trail.push(((1, 1),))
        trail.push(((2, 2),))
        trail.push(((3, 3),))
        echoes = trail.echoes()
        contours = [contour for contour, _ in echoes]
        alphas = [alpha for _, alpha in echoes]
        assert contours == [((1, 1),), ((2, 2),), ((3, 3),)]
        assert alphas[0] < alphas[1] < alphas[2]
        assert alphas == [echo_alpha(0, 3), echo_alpha(1, 3), echo_alpha(2, 3)]


class TestBoxCentroid:
    def test_centroid_is_midpoint(self) -> None:
        assert box_centroid((10, 20, 30, 50)) == (20, 35)


class TestMatchFacesToTracks:
    def test_near_track_is_matched(self) -> None:
        result = match_faces_to_tracks(
            face_centroids=[(10, 10)],
            track_ids=[1],
            track_centroids=[(12, 11)],
            max_distance_px=5.0,
        )
        assert result == [1]

    def test_far_track_is_not_matched(self) -> None:
        result = match_faces_to_tracks(
            face_centroids=[(100, 100)],
            track_ids=[1],
            track_centroids=[(0, 0)],
            max_distance_px=5.0,
        )
        assert result == [None]

    def test_two_faces_match_two_tracks_by_nearest(self) -> None:
        result = match_faces_to_tracks(
            face_centroids=[(0, 0), (100, 100)],
            track_ids=[1, 2],
            track_centroids=[(2, 2), (98, 101)],
            max_distance_px=10.0,
        )
        assert result == [1, 2]

    def test_conflicting_faces_only_nearer_one_claims_track(self) -> None:
        result = match_faces_to_tracks(
            face_centroids=[(0, 0), (1, 1)],
            track_ids=[5],
            track_centroids=[(0, 0)],
            max_distance_px=10.0,
        )
        assert result == [5, None]

    def test_no_tracks_yields_all_none(self) -> None:
        result = match_faces_to_tracks(
            face_centroids=[(0, 0), (1, 1)],
            track_ids=[],
            track_centroids=[],
            max_distance_px=10.0,
        )
        assert result == [None, None]


class TestNormalizedDistance:
    def test_half_of_box_width_on_a_square_box(self) -> None:
        box = (0, 0, 100, 100)
        distance = normalized_distance((0, 0), (50, 0), box)
        assert distance == pytest.approx(50 / (100 * (2**0.5)))

    def test_zero_size_box_yields_zero(self) -> None:
        assert normalized_distance((0, 0), (5, 5), (10, 10, 10, 10)) == 0.0


class TestWireStrength:
    def test_zero_distance_is_full_strength(self) -> None:
        assert wire_strength(0.0, WIRE_MAX_DISTANCE_NORM) == pytest.approx(1.0)

    def test_half_of_max_distance_is_half_strength(self) -> None:
        assert wire_strength(0.25, 0.5) == pytest.approx(0.5)

    def test_distance_at_max_is_none(self) -> None:
        assert wire_strength(0.5, 0.5) is None

    def test_distance_beyond_max_is_none(self) -> None:
        assert wire_strength(0.6, 0.5) is None


class TestWireAlpha:
    def test_zero_strength_is_minimum_alpha(self) -> None:
        assert wire_alpha(0.0) == pytest.approx(90 / 255)

    def test_full_strength_is_maximum_alpha(self) -> None:
        assert wire_alpha(1.0) == pytest.approx(220 / 255)

    def test_half_strength_is_midpoint_alpha(self) -> None:
        assert wire_alpha(0.5) == pytest.approx((90 + 65) / 255)


class TestSelectWireSegments:
    def test_only_pairs_within_range_survive(self) -> None:
        box = (0, 0, 100, 100)
        points = [(0, 0), (10, 0), (100, 100)]
        result = select_wire_segments(points, box, max_distance_norm=0.5, max_wires=32)
        assert len(result) == 1
        assert result[0].a == (0, 0)
        assert result[0].b == (10, 0)
        assert result[0].strength == pytest.approx(0.8586, abs=1e-3)

    def test_result_is_capped_and_sorted_by_strength_descending(self) -> None:
        box = (0, 0, 1000, 1000)
        # A cluster of points close together yields many strong, near-tied pairs.
        points = [(x, 0) for x in range(0, 40, 2)]
        result = select_wire_segments(points, box, max_distance_norm=0.5, max_wires=3)
        assert len(result) == 3
        strengths = [segment.strength for segment in result]
        assert strengths == sorted(strengths, reverse=True)


class TestRdpEpsilonPx:
    def test_scales_with_box_diagonal(self) -> None:
        box = (0, 0, 100, 100)
        diagonal = (100**2 + 100**2) ** 0.5
        assert rdp_epsilon_px(box) == pytest.approx(RDP_EPSILON_NORM * diagonal)

    def test_larger_box_yields_larger_epsilon(self) -> None:
        assert rdp_epsilon_px((0, 0, 200, 200)) > rdp_epsilon_px((0, 0, 100, 100))


class TestExpandBox:
    def test_expands_symmetrically_by_ratio(self) -> None:
        assert expand_box((10, 10, 110, 60), margin_ratio=0.1) == (0, 5, 120, 65)

    def test_zero_ratio_is_a_no_op(self) -> None:
        assert expand_box((10, 10, 110, 60), margin_ratio=0.0) == (10, 10, 110, 60)


class TestRoundedRectCornerCenters:
    def test_corners_are_inset_by_radius(self) -> None:
        result = rounded_rect_corner_centers((10, 20, 110, 220), radius=10)
        assert result == ((20, 30), (100, 30), (100, 210), (20, 210))


class TestHeadEllipseGeometry:
    def test_extends_upward_for_hair(self) -> None:
        geometry = head_ellipse_geometry((0, 0, 100, 140), upward_extend_ratio=0.3)
        assert geometry.center == (50, 49)
        assert geometry.axes == (50, 91)
        assert geometry.angle == 0.0


class TestPixelateDims:
    def test_evenly_divisible_dims(self) -> None:
        assert pixelate_dims(120, 140, block_px=12) == (10, 12)

    def test_never_smaller_than_one_pixel(self) -> None:
        assert pixelate_dims(4, 4, block_px=100) == (1, 1)


class TestScanlineFactor:
    def test_row_zero_is_base(self) -> None:
        assert scanline_factor(0.0, base=0.95, amplitude=0.05) == pytest.approx(0.95)

    def test_row_mid_is_base_plus_amplitude(self) -> None:
        assert scanline_factor(0.5, base=0.95, amplitude=0.05) == pytest.approx(1.0)

    def test_row_end_returns_to_base(self) -> None:
        assert scanline_factor(1.0, base=0.95, amplitude=0.05) == pytest.approx(0.95, abs=1e-9)


class TestJitteredContour:
    def test_scales_around_centroid_and_offsets(self) -> None:
        contour = ((0, 0), (20, 0), (20, 20), (0, 20))
        result = jittered_contour(contour, scale=0.5, offset=(5, 5))
        assert result == ((10, 10), (20, 10), (20, 20), (10, 20))

    def test_empty_contour_is_unchanged(self) -> None:
        assert jittered_contour((), scale=0.5, offset=(5, 5)) == ()


class TestApplyVariantToFaceDebugHud:
    """`debug_hud` gates the HUD overlay (box border, marker, labels); mask rendering
    itself is unaffected either way."""

    def _face(self) -> DetectedFace:
        return DetectedFace(box=(50, 50, 120, 120), score=0.9, landmarks=())

    def test_hud_is_not_drawn_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[object] = []
        monkeypatch.setattr(poc4_wired_mask, "_draw_hud", lambda *args: calls.append(args))
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        apply_variant_to_face(
            frame, self._face(), Variant.WIRED_PLEXUS, frame_index=0, trail=EchoTrail()
        )
        assert calls == []

    def test_hud_is_drawn_when_enabled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[object] = []
        monkeypatch.setattr(poc4_wired_mask, "_draw_hud", lambda *args: calls.append(args))
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        apply_variant_to_face(
            frame,
            self._face(),
            Variant.WIRED_PLEXUS,
            frame_index=0,
            trail=EchoTrail(),
            debug_hud=True,
        )
        assert len(calls) == 1
