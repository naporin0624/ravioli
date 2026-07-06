import numpy as np
import numpy.typing as npt
import pytest
from cv2.typing import MatLike

from web_cam_mask.core import pipeline as pipeline_module
from web_cam_mask.core.capture import CameraSource
from web_cam_mask.core.pipeline import PipelineConfig, run_pipeline, should_publish


class TestShouldPublish:
    def test_ungated_always_publishes(self) -> None:
        assert should_publish(gated=False, mask=None) is True

    def test_gated_holds_until_first_mask(self) -> None:
        assert should_publish(gated=True, mask=None) is False

    def test_gated_publishes_with_mask(self) -> None:
        mask = np.zeros((4, 4), dtype=np.uint8)
        assert should_publish(gated=True, mask=mask) is True


class FakeCaptureDevice:
    """A fake conforming to the CaptureDevice protocol, for hardware-free tests.

    Mirrors tests/core/test_capture.py:15-37; duplicated here so this test module
    stays self-contained (no cross-test-module import, no shared conftest yet).
    """

    def __init__(self, frames: list[np.ndarray], *, opened_after_exhausted: bool = True) -> None:
        self._frames = frames
        self._index = 0
        self._opened_after_exhausted = opened_after_exhausted
        self.released = False

    def read(self) -> tuple[bool, np.ndarray]:
        if self._index >= len(self._frames):
            return False, np.zeros((1, 1, 3), dtype=np.uint8)
        frame = self._frames[self._index]
        self._index += 1
        return True, frame

    def isOpened(self) -> bool:  # noqa: N802 - mirrors cv2.VideoCapture's method name
        if self._index >= len(self._frames):
            return self._opened_after_exhausted
        return True

    def release(self) -> None:
        self.released = True


class RecordingSink:
    """FrameSink protocol 実装: publish されたフレームを記録するだけ。"""

    def __init__(self) -> None:
        self.published: list[np.ndarray] = []

    def publish(self, frame_rgba: np.ndarray) -> None:
        self.published.append(frame_rgba)

    def close(self) -> None:
        pass


class InstantSegmenter:
    """即座に全面マスクを返す fake。呼び出し回数を記録する。"""

    def __init__(self) -> None:
        self.calls = 0

    def person_mask(self, frame_bgr: MatLike, out_size: tuple[int, int]) -> npt.NDArray[np.uint8]:
        self.calls += 1
        width, height = out_size
        return np.full((height, width), 255, dtype=np.uint8)


class FailingSegmenter:
    def person_mask(self, frame_bgr: MatLike, out_size: tuple[int, int]) -> npt.NDArray[np.uint8]:
        raise RuntimeError("model exploded")


def _frames(count: int) -> list[np.ndarray]:
    return [np.full((36, 64, 3), 128, dtype=np.uint8) for _ in range(count)]


def _source(count: int) -> CameraSource:
    return CameraSource(capture=FakeCaptureDevice(_frames(count), opened_after_exhausted=False))


class TestRunPipeline:
    def test_ungated_publishes_and_exits_zero_on_end_of_stream(self) -> None:
        sink = RecordingSink()
        config = PipelineConfig(camera_index=0, gate_to_persons=False)
        code = run_pipeline(config, _source(5), sink, segmenter=None)
        assert code == 0
        # capture と render は非同期(latest-wins)なので全フレーム描画は保証されない
        assert 1 <= len(sink.published) <= 5

    def test_gated_publishes_after_first_mask(self) -> None:
        sink = RecordingSink()
        seg = InstantSegmenter()
        config = PipelineConfig(camera_index=0, gate_to_persons=True)
        code = run_pipeline(config, _source(50), sink, seg)
        assert code == 0
        assert len(sink.published) >= 1
        assert 1 <= seg.calls <= 50  # latest-wins: フレーム毎に呼ばれるとは限らない

    def test_gated_requires_segmenter(self) -> None:
        config = PipelineConfig(camera_index=0, gate_to_persons=True)
        with pytest.raises(ValueError):
            run_pipeline(config, _source(1), RecordingSink(), None)

    def test_seg_worker_death_exits_nonzero_and_publishes_nothing(self) -> None:
        sink = RecordingSink()
        config = PipelineConfig(camera_index=0, gate_to_persons=True)
        code = run_pipeline(config, _source(300), sink, FailingSegmenter())
        assert code == 1
        assert sink.published == []  # マスクが一度も来ないので何も流れない

    def test_capture_failure_exits_nonzero(self, capsys: pytest.CaptureFixture[str]) -> None:
        # 開いたまま read だけ失敗し続けるデバイス → ReadFailed が 30 連続 → CaptureFailed
        source = CameraSource(capture=FakeCaptureDevice([], opened_after_exhausted=True))
        config = PipelineConfig(camera_index=0, gate_to_persons=False)
        code = run_pipeline(config, source, RecordingSink(), None)
        assert code == 1
        assert "too many consecutive read failures" in capsys.readouterr().out

    def test_periodic_fps_line_is_printed_during_run(
        self, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # FPS_REPORT_INTERVAL_S=2.0 s は実時間ベースでテストするには長すぎるので 0.0 に
        # 差し替える。FpsMeter.tick は elapsed<=0.0 のフレームだけ報告を抑制するので、
        # report_interval_s=0.0 なら最初のフレーム以降ほぼ毎フレーム報告が発火する。
        monkeypatch.setattr(pipeline_module, "FPS_REPORT_INTERVAL_S", 0.0)
        sink = RecordingSink()
        config = PipelineConfig(camera_index=0, gate_to_persons=False)
        code = run_pipeline(config, _source(20), sink, segmenter=None)
        assert code == 0
        lines = capsys.readouterr().out.splitlines()
        periodic_lines = [line for line in lines if line.startswith("fps=") and "tris=" in line]
        assert len(periodic_lines) >= 1
        assert " fx=" in periodic_lines[0]
        # 最終サマリ行は別フォーマット(frames=... で始まり seg_hz= を含む)であり続ける
        summary_lines = [line for line in lines if line.startswith("frames=")]
        assert len(summary_lines) == 1
        assert "seg_hz=" in summary_lines[0]

    def test_capture_worker_crash_exits_nonzero_with_crash_reason(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        class ExplodingCaptureDevice:
            def read(self) -> tuple[bool, np.ndarray]:
                raise RuntimeError("device unplugged")

            def isOpened(self) -> bool:  # noqa: N802 - mirrors cv2.VideoCapture
                return True

            def release(self) -> None:
                pass

        source = CameraSource(capture=ExplodingCaptureDevice())
        config = PipelineConfig(camera_index=0, gate_to_persons=False)
        code = run_pipeline(config, source, RecordingSink(), None)
        assert code == 1
        assert "capture worker crashed" in capsys.readouterr().out
