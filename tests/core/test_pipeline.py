import time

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


class PacedCaptureDevice:
    """A fake that sleeps inside `read()`, so capture is much slower than a fast tick.

    Used to prove the render loop is decoupled from the capture rate: with the source
    alive for ~len(frames) * delay_s seconds, a much faster render_fps should still
    re-render the latest (unchanged) frame on every tick, producing far more publishes
    than frames supplied.
    """

    def __init__(self, frames: list[np.ndarray], delay_s: float) -> None:
        self._frames = frames
        self._delay_s = delay_s
        self._index = 0

    def read(self) -> tuple[bool, np.ndarray]:
        time.sleep(self._delay_s)
        if self._index >= len(self._frames):
            return False, np.zeros((1, 1, 3), dtype=np.uint8)
        frame = self._frames[self._index]
        self._index += 1
        return True, frame

    def isOpened(self) -> bool:  # noqa: N802 - mirrors cv2.VideoCapture's method name
        return self._index < len(self._frames)

    def release(self) -> None:
        pass


class TestRunPipeline:
    def test_ungated_publishes_and_exits_zero_on_end_of_stream(self) -> None:
        sink = RecordingSink()
        # tick 駆動では capture 停止を検知した時点で drain なしに即終了するため、遅延なしの
        # FakeCaptureDevice だと capture が最初の render tick より先に全フレームを読み切り
        # 1 枚も publish されないまま抜けうる(実カメラの read() はセンサーレートでブロック
        # するので非現実的な競合)。数 tick 分は生きているようわずかな遅延を入れる。
        source = CameraSource(capture=PacedCaptureDevice(_frames(5), delay_s=0.01))
        config = PipelineConfig(camera_index=0, gate_to_persons=False)
        code = run_pipeline(config, source, sink, segmenter=None)
        assert code == 0
        # render は tick 駆動(config.render_fps)で capture とは非同期: 同じ最新フレーム
        # を毎 tick 再描画しうるので、供給フレーム数を超えて publish されてもよい。
        assert len(sink.published) >= 1

    def test_gated_publishes_after_first_mask(self) -> None:
        sink = RecordingSink()
        seg = InstantSegmenter()
        source = CameraSource(capture=PacedCaptureDevice(_frames(50), delay_s=0.005))
        config = PipelineConfig(camera_index=0, gate_to_persons=True)
        code = run_pipeline(config, source, sink, seg)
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
        # tick 駆動では capture 停止を検知した時点で即終了する(drain なし)ので、
        # 遅延なしの FakeCaptureDevice だと capture が render loop の最初の tick より先に
        # 20 フレーム全部を読み切って終わってしまい、1 枚も publish されないまま抜けうる。
        # 実カメラの read() はセンサーレートでブロックするので、これは非現実的な競合。
        # 数 tick 分は capture が生きているようにわずかな遅延を入れる。
        source = CameraSource(capture=PacedCaptureDevice(_frames(20), delay_s=0.01))
        config = PipelineConfig(camera_index=0, gate_to_persons=False)
        code = run_pipeline(config, source, sink, segmenter=None)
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

    def test_render_loop_decouples_from_capture_rate(self) -> None:
        # デカップリング証明: capture は 1 read = 0.02s のペース(5 フレーム供給で
        # 生存 ~0.1s)。render_fps=200(interval=0.005s)なら、その間に同じ最新フレームを
        # 繰り返し再描画して 200Hz * 0.1s ≈ 20 publish 相当になるはず — 5 フレームという
        # 供給数を大きく超える publish は「render が capture 到着を待っていない」証拠。
        sink = RecordingSink()
        source = CameraSource(capture=PacedCaptureDevice(_frames(5), delay_s=0.02))
        config = PipelineConfig(camera_index=0, gate_to_persons=False, render_fps=200.0)

        code = run_pipeline(config, source, sink, segmenter=None)

        assert code == 0
        assert len(sink.published) > 5

    def test_notify_storm_does_not_break_render_fps_ceiling(self) -> None:
        # notify 嵐での天井検証: capture が delay_s=0.005 というきわめて速いペースで
        # new-frame notify を出し続けても、render_fps=20 の tick 間隔自体は破れては
        # ならない。修正前は単発の cond.wait(wait_s) が期限を再チェックせずに publish
        # していたため、notify 側のレート(~150-200/s)に張り付いて自走していた
        # (実測: render-fps=30 指定で ~40fps)。
        sink = RecordingSink()
        source = CameraSource(capture=PacedCaptureDevice(_frames(150), delay_s=0.005))
        config = PipelineConfig(camera_index=0, gate_to_persons=False, render_fps=20.0)

        before = time.monotonic()
        code = run_pipeline(config, source, sink, segmenter=None)
        elapsed = time.monotonic() - before

        assert code == 0
        # 天井は固定数ではなくレートで判定する: time.sleep(0.005) は OS スケジューラ
        # 次第で実測 ~7ms まで伸びるため走行時間が固定できず、正しく 20fps にキャップ
        # された走行でも publish 数は生存時間に比例して揺れる(実測: ~1.0-1.09s 走行で
        # 19〜21 publish — 固定天井 20 だと正常系が落ちる)。elapsed 実測に対する
        # 20fps + 50% ヘッドルーム + 端数 2 を上限にすれば、正常系は余裕で収まり、
        # notify 嵐に張り付く修正前の挙動(実測 148 publish vs 上限 ~33)は一桁違いの
        # RED のまま。
        assert len(sink.published) <= elapsed * 20.0 * 1.5 + 2

    def test_invalid_render_fps_raises_value_error(self) -> None:
        config = PipelineConfig(camera_index=0, gate_to_persons=False, render_fps=0.0)

        with pytest.raises(ValueError):
            run_pipeline(config, _source(1), RecordingSink(), None)

    def test_rotation_90_publishes_portrait_frames(self) -> None:
        sink = RecordingSink()
        source = CameraSource(capture=PacedCaptureDevice(_frames(5), delay_s=0.01))
        config = PipelineConfig(camera_index=0, gate_to_persons=False, rotation=90)
        code = run_pipeline(config, source, sink, segmenter=None)
        assert code == 0
        assert len(sink.published) >= 1
        # 入力 (h=36, w=64) の横長が、90° 回転で縦長 (h=64, w=36) として publish される
        assert all(frame.shape[:2] == (64, 36) for frame in sink.published)

    def test_default_rotation_is_zero(self) -> None:
        config = PipelineConfig(camera_index=0)
        assert config.rotation == 0
