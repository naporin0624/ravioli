import time

import numpy as np
import numpy.typing as npt
import pytest
import torch
from cv2.typing import MatLike

from ravioli.core import pipeline as pipeline_module
from ravioli.core.capture import ReadFailed, SyphonSource
from ravioli.core.pipeline import PipelineConfig, run_pipeline, should_publish


@pytest.fixture(autouse=True)
def _identity_texture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ravioli.core.capture._texture_to_bgra", lambda texture: texture)


class TestPipelineConfigSegDevice:
    def test_default_resolves_to_mps_when_available(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
        assert PipelineConfig().seg_device == "mps"

    def test_default_resolves_to_cpu_when_unavailable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
        assert PipelineConfig().seg_device == "cpu"


class TestShouldPublish:
    def test_ungated_always_publishes(self) -> None:
        assert should_publish(gated=False, mask=None) is True

    def test_gated_holds_until_first_mask(self) -> None:
        assert should_publish(gated=True, mask=None) is False

    def test_gated_publishes_with_mask(self) -> None:
        mask = np.zeros((4, 4), dtype=np.uint8)
        assert should_publish(gated=True, mask=mask) is True


class FakeRunLoopPump:
    def update_run_loop(self) -> None:
        return None


def _frames(count: int, *, width: int = 4, height: int = 4) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for i in range(count):
        frame = np.zeros((height, width, 4), dtype=np.uint8)
        frame[:, :, 3] = 255
        frame[:, :, 0] = i % 256
        out.append(frame)
    return out


class PacedSyphonClient:
    """delay_s ごとに1フレーム。尽きたら is_valid=False(EndOfStream 相当)。"""

    def __init__(self, frames: list[np.ndarray], *, delay_s: float) -> None:
        self._frames = frames
        self._delay_s = delay_s
        self._index = 0
        self._last = time.monotonic()
        self.stopped = False

    @property
    def is_valid(self) -> bool:
        return self._index < len(self._frames)

    @property
    def has_new_frame(self) -> bool:
        if self._index >= len(self._frames):
            return False
        if time.monotonic() - self._last < self._delay_s:
            return False
        return True

    @property
    def new_frame_image(self) -> object:
        frame = self._frames[self._index]
        self._index += 1
        self._last = time.monotonic()
        return frame

    def stop(self) -> None:
        self.stopped = True


def _source(count: int, *, delay_s: float = 0.0, width: int = 4, height: int = 4) -> SyphonSource:
    return SyphonSource(
        client=PacedSyphonClient(_frames(count, width=width, height=height), delay_s=delay_s),
        pump=FakeRunLoopPump(),
    )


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


class IdleThenEndClient:
    """最初の数 poll は idle、その後 is_valid=False で正常終了。フレームは出さない。"""

    def __init__(self, idle_polls: int) -> None:
        self._remaining = idle_polls
        self.stopped = False

    @property
    def is_valid(self) -> bool:
        return self._remaining > 0

    @property
    def has_new_frame(self) -> bool:
        self._remaining -= 1
        return False

    @property
    def new_frame_image(self) -> object:
        raise AssertionError("no frame should be read")

    def stop(self) -> None:
        self.stopped = True


class ExplodingSyphonClient:
    """is_valid の参照そのものが例外を投げる fake — capture worker のクラッシュ経路用。"""

    @property
    def is_valid(self) -> bool:
        raise RuntimeError("device unplugged")

    @property
    def has_new_frame(self) -> bool:
        return False

    @property
    def new_frame_image(self) -> object:
        raise AssertionError("no frame should be read")

    def stop(self) -> None:
        return None


class TestRunPipeline:
    def test_ungated_publishes_and_exits_zero_on_end_of_stream(self) -> None:
        sink = RecordingSink()
        # tick 駆動では capture 停止を検知した時点で drain なしに即終了するため、遅延なしの
        # PacedSyphonClient だと capture が最初の render tick より先に全フレームを読み切り
        # 1 枚も publish されないまま抜けうる(実カメラの read() はセンサーレートでブロック
        # するので非現実的な競合)。数 tick 分は生きているようわずかな遅延を入れる。
        source = _source(5, delay_s=0.01)
        config = PipelineConfig(source_name="", gate_to_persons=False)
        code = run_pipeline(config, source, sink, segmenter=None)
        assert code == 0
        # render は tick 駆動(config.render_fps)で capture とは非同期: 同じ最新フレーム
        # を毎 tick 再描画しうるので、供給フレーム数を超えて publish されてもよい。
        assert len(sink.published) >= 1

    def test_gated_publishes_after_first_mask(self) -> None:
        sink = RecordingSink()
        seg = InstantSegmenter()
        source = _source(50, delay_s=0.005)
        config = PipelineConfig(source_name="", gate_to_persons=True)
        code = run_pipeline(config, source, sink, seg)
        assert code == 0
        assert len(sink.published) >= 1
        assert 1 <= seg.calls <= 50  # latest-wins: フレーム毎に呼ばれるとは限らない

    def test_gated_requires_segmenter(self) -> None:
        config = PipelineConfig(source_name="", gate_to_persons=True)
        with pytest.raises(ValueError):
            run_pipeline(config, _source(1), RecordingSink(), None)

    def test_seg_worker_death_exits_nonzero_and_publishes_nothing(self) -> None:
        sink = RecordingSink()
        config = PipelineConfig(source_name="", gate_to_persons=True)
        # delay_s なしだと 300 フレームの capture が(cv2 変換込みでも)一瞬で尽きてしまい、
        # 初回フレームで即座に失敗する seg スレッドがスケジュールされる前に capture が
        # CaptureEnded に落ちて exit 0 になるレースがあった。capture を確実に生かしておく
        # ため、他のペース調整テストと同じ短い delay_s を入れる。
        code = run_pipeline(config, _source(300, delay_s=0.001), sink, FailingSegmenter())
        assert code == 1
        assert sink.published == []  # マスクが一度も来ないので何も流れない

    def test_capture_failure_exits_nonzero(
        self, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # SyphonSource の read_frame_bgr は構造的に ReadFailed を返さない
        # (EndOfStream/FrameIdle/FrameReadyBgr のみ)。失敗カウンタの閾値到達は capture
        # ソース非依存の _capture_worker 側ロジックなので、read_frame_bgr を差し替えて
        # ReadFailed を返し続けさせて検証する。
        def _always_read_failed(source: SyphonSource, frame_index: int) -> ReadFailed:
            return ReadFailed()

        monkeypatch.setattr(pipeline_module, "read_frame_bgr", _always_read_failed)
        config = PipelineConfig(source_name="", gate_to_persons=False)
        code = run_pipeline(config, _source(0), RecordingSink(), None)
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
        # 遅延なしの PacedSyphonClient だと capture が render loop の最初の tick より先に
        # 20 フレーム全部を読み切って終わってしまい、1 枚も publish されないまま抜けうる。
        # 実カメラの read() はセンサーレートでブロックするので、これは非現実的な競合。
        # 数 tick 分は capture が生きているようにわずかな遅延を入れる。
        source = _source(20, delay_s=0.01)
        config = PipelineConfig(source_name="", gate_to_persons=False)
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
        source = SyphonSource(client=ExplodingSyphonClient(), pump=FakeRunLoopPump())
        config = PipelineConfig(source_name="", gate_to_persons=False)
        code = run_pipeline(config, source, RecordingSink(), None)
        assert code == 1
        assert "capture worker crashed" in capsys.readouterr().out

    def test_render_loop_decouples_from_capture_rate(self) -> None:
        # デカップリング証明: capture は 1 read = 0.02s のペース(5 フレーム供給で
        # 生存 ~0.1s)。render_fps=200(interval=0.005s)なら、その間に同じ最新フレームを
        # 繰り返し再描画して 200Hz * 0.1s ≈ 20 publish 相当になるはず — 5 フレームという
        # 供給数を大きく超える publish は「render が capture 到着を待っていない」証拠。
        sink = RecordingSink()
        source = _source(5, delay_s=0.02)
        config = PipelineConfig(source_name="", gate_to_persons=False, render_fps=200.0)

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
        source = _source(150, delay_s=0.005)
        config = PipelineConfig(source_name="", gate_to_persons=False, render_fps=20.0)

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
        config = PipelineConfig(source_name="", gate_to_persons=False, render_fps=0.0)

        with pytest.raises(ValueError):
            run_pipeline(config, _source(1), RecordingSink(), None)

    def test_rotation_90_publishes_portrait_frames(self) -> None:
        sink = RecordingSink()
        source = _source(5, delay_s=0.01, width=64, height=36)
        config = PipelineConfig(source_name="", gate_to_persons=False, rotation=90)
        code = run_pipeline(config, source, sink, segmenter=None)
        assert code == 0
        assert len(sink.published) >= 1
        # 入力 (h=36, w=64) の横長が、90° 回転で縦長 (h=64, w=36) として publish される
        assert all(frame.shape[:2] == (64, 36) for frame in sink.published)

    def test_default_rotation_is_zero(self) -> None:
        config = PipelineConfig(source_name="")
        assert config.rotation == 0

    def test_idle_polls_do_not_trigger_capture_failure(self) -> None:
        # idle が失敗カウントされるなら 30 未満で CaptureFailed になる。ここでは 50 回
        # idle させてから EndOfStream に落ちるので、正常終了 (exit 0) になるはず。
        source = SyphonSource(client=IdleThenEndClient(idle_polls=50), pump=FakeRunLoopPump())
        config = PipelineConfig(source_name="", gate_to_persons=False)

        exit_code = run_pipeline(config, source, RecordingSink(), segmenter=None)

        assert exit_code == 0
