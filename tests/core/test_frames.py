import numpy as np

from web_cam_mask.core.frames import (
    FpsMeter,
    bgr_to_rgba,
    rotate_bgr,
    synthetic_rgba_frame,
)


class TestFpsMeter:
    def test_first_tick_is_baseline_and_reports_nothing(self) -> None:
        meter = FpsMeter(report_interval_s=2.0)
        assert meter.tick(0.0) is None

    def test_no_report_before_interval_elapses(self) -> None:
        meter = FpsMeter(report_interval_s=2.0)
        assert meter.tick(0.0) is None
        assert meter.tick(1.0) is None
        assert meter.tick(1.9) is None

    def test_reports_interval_fps_when_interval_elapses(self) -> None:
        meter = FpsMeter(report_interval_s=2.0)
        meter.tick(0.0)
        for step in range(1, 20):
            assert meter.tick(step * 0.1) is None
        fps = meter.tick(2.0)
        assert fps is not None
        assert fps == 10.0

    def test_interval_resets_after_report(self) -> None:
        meter = FpsMeter(report_interval_s=1.0)
        meter.tick(0.0)
        assert meter.tick(1.0) == 1.0
        assert meter.tick(1.5) is None
        assert meter.tick(2.0) == 2.0

    def test_summary_with_no_ticks_is_zero(self) -> None:
        meter = FpsMeter(report_interval_s=2.0)
        result = meter.summary()
        assert result.total_frames == 0
        assert result.mean_fps == 0.0

    def test_summary_with_single_tick_has_zero_mean(self) -> None:
        meter = FpsMeter(report_interval_s=2.0)
        meter.tick(5.0)
        result = meter.summary()
        assert result.total_frames == 1
        assert result.mean_fps == 0.0

    def test_summary_mean_fps_spans_first_to_last_tick(self) -> None:
        meter = FpsMeter(report_interval_s=10.0)
        for step in range(5):
            meter.tick(step * 0.5)
        result = meter.summary()
        assert result.total_frames == 5
        assert result.mean_fps == 2.0


class TestBgrToRgba:
    def test_shape_dtype_and_contiguity(self) -> None:
        bgr = np.zeros((4, 6, 3), dtype=np.uint8)
        rgba = bgr_to_rgba(bgr)
        assert rgba.shape == (4, 6, 4)
        assert rgba.dtype == np.uint8
        assert rgba.flags["C_CONTIGUOUS"]

    def test_channel_order_is_swapped_and_alpha_opaque(self) -> None:
        pure_blue_bgr = np.zeros((1, 1, 3), dtype=np.uint8)
        pure_blue_bgr[0, 0] = (255, 0, 0)
        rgba = bgr_to_rgba(pure_blue_bgr)
        assert tuple(rgba[0, 0]) == (0, 0, 255, 255)


class TestSyntheticRgbaFrame:
    def test_shape_dtype_and_contiguity(self) -> None:
        frame = synthetic_rgba_frame(width=8, height=6, phase=0)
        assert frame.shape == (6, 8, 4)
        assert frame.dtype == np.uint8
        assert frame.flags["C_CONTIGUOUS"]

    def test_alpha_channel_is_opaque(self) -> None:
        frame = synthetic_rgba_frame(width=8, height=6, phase=3)
        assert np.all(frame[:, :, 3] == 255)

    def test_pattern_moves_with_phase(self) -> None:
        first = synthetic_rgba_frame(width=8, height=6, phase=0)
        later = synthetic_rgba_frame(width=8, height=6, phase=50)
        assert not np.array_equal(first, later)

    def test_single_row_frame_does_not_divide_by_zero(self) -> None:
        frame = synthetic_rgba_frame(width=4, height=1, phase=0)
        assert frame.shape == (1, 4, 4)


class TestRotateBgr:
    """2x3(h=2, w=3) の非対称フレームで 4 方向の画素位置を厳密に検証する。

    各画素の B チャンネルに一意な値を入れる:
        [[0, 1, 2],
         [3, 4, 5]]
    """

    @staticmethod
    def _asymmetric_frame() -> np.ndarray:
        frame = np.zeros((2, 3, 3), dtype=np.uint8)
        frame[:, :, 0] = np.arange(6, dtype=np.uint8).reshape(2, 3)
        return frame

    def test_rotate_0_returns_frame_unchanged(self) -> None:
        frame = self._asymmetric_frame()
        result = rotate_bgr(frame, 0)
        assert np.array_equal(result, frame)

    def test_rotate_90_clockwise_pixel_positions(self) -> None:
        # 時計回り 90°: (h=2, w=3) -> (h=3, w=2)。左下の画素が左上に来る。
        result = rotate_bgr(self._asymmetric_frame(), 90)
        assert result.shape == (3, 2, 3)
        expected = np.array([[3, 0], [4, 1], [5, 2]], dtype=np.uint8)
        assert np.array_equal(result[:, :, 0], expected)

    def test_rotate_180_pixel_positions(self) -> None:
        result = rotate_bgr(self._asymmetric_frame(), 180)
        assert result.shape == (2, 3, 3)
        expected = np.array([[5, 4, 3], [2, 1, 0]], dtype=np.uint8)
        assert np.array_equal(result[:, :, 0], expected)

    def test_rotate_270_clockwise_pixel_positions(self) -> None:
        # 時計回り 270° = 反時計回り 90°: 右上の画素が左上に来る。
        result = rotate_bgr(self._asymmetric_frame(), 270)
        assert result.shape == (3, 2, 3)
        expected = np.array([[2, 5], [1, 4], [0, 3]], dtype=np.uint8)
        assert np.array_equal(result[:, :, 0], expected)

    def test_rotate_90_then_270_is_identity(self) -> None:
        frame = self._asymmetric_frame()
        assert np.array_equal(rotate_bgr(rotate_bgr(frame, 90), 270), frame)

    def test_rotate_90_four_times_is_identity(self) -> None:
        frame = self._asymmetric_frame()
        result = frame
        for _ in range(4):
            result = rotate_bgr(result, 90)
        assert np.array_equal(result, frame)
