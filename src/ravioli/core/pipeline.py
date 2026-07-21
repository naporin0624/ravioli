"""Threaded mask pipeline: capture / segmentation / render, all latest-wins.

- capture スレッド: ブロッキング read 専任。最新フレームスロットを更新して notify。
- seg スレッド: 最新フレームを自分のペースでセグメント(処理中に来たフレームは捨てる)。
- render loop(メインスレッド): config.render_fps の固定 tick で駆動する。新フレームを
  待たず、毎 tick 最新フレームを fx にかけて publish するので、time_sec 駆動の LFO/shatter
  はカメラが遅くても/フレームが変わらなくても進み続ける — 60fps ストレッチの根拠。
実行は常に無期限。KeyboardInterrupt が唯一の正常な対話的終了。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Protocol, assert_never

import numpy as np
import numpy.typing as npt
from cv2.typing import MatLike

from ravioli.core.capture import (
    EndOfStream,
    FrameIdle,
    FrameReadyBgr,
    FrameSource,
    ReadFailed,
    read_frame_bgr,
)
from ravioli.core.detection import SegDevice, dilate_mask, resolve_seg_device
from ravioli.core.effects.polytrace import (
    PolytraceParams,
    PolytraceState,
    process_frame,
    working_size,
)
from ravioli.core.frames import FpsMeter, Rotation, bgr_to_rgba, rotate_bgr
from ravioli.core.sink import FrameSink

MAX_CONSECUTIVE_READ_FAILURES = 30
FPS_REPORT_INTERVAL_S = 2.0
SEG_IDLE_WAIT_S = 0.005
SYPHON_POLL_INTERVAL_S = 0.001
WORKER_JOIN_TIMEOUT_S = 1.0
# 既定 0px = PoC5 のタイトな輪郭を優先(2026-07-06 ステークホルダー決定)。
# フレッシュネス安全マージンが要る場合は --dilate で正の値を指定する。
DEFAULT_MASK_DILATE_PX = 0
DEFAULT_RENDER_FPS = 60.0


class SegmenterLike(Protocol):
    def person_mask(
        self, frame_bgr: MatLike, out_size: tuple[int, int]
    ) -> npt.NDArray[np.uint8]: ...


@dataclass(frozen=True)
class PipelineConfig:
    source_name: str = ""
    server_name: str = "ravioli"
    params: PolytraceParams = field(default_factory=PolytraceParams)
    gate_to_persons: bool = True
    mask_dilate_px: int = DEFAULT_MASK_DILATE_PX
    render_fps: float = DEFAULT_RENDER_FPS
    rotation: Rotation = 0
    seg_device: SegDevice = field(default_factory=resolve_seg_device)


@dataclass(frozen=True)
class CaptureEnded:
    """ソースが尽きた(EndOfStream)— 正常終了。"""


@dataclass(frozen=True)
class CaptureFailed:
    """capture が続行不能になった — 異常終了。`reason` が原因を区別する。"""

    reason: str = "too many consecutive read failures"


type CaptureStopReason = CaptureEnded | CaptureFailed


def should_publish(gated: bool, mask: npt.NDArray[np.uint8] | None) -> bool:
    """gate 有効時は初回マスクが届くまで publish しない(素顔を 1 フレームも流さない)。"""
    return not gated or mask is not None


class _SharedState:
    """全スレッド共有の可変状態。`cond` の lock 配下でのみ読み書きする。"""

    def __init__(self) -> None:
        self.cond = threading.Condition()
        self.latest_frame: MatLike | None = None  # BGR
        self.frame_seq = 0
        self.latest_mask: npt.NDArray[np.uint8] | None = None
        self.seg_count = 0
        self.seg_failed = False
        self.capture_stopped: CaptureStopReason | None = None


def _capture_worker(
    state: _SharedState, source: FrameSource, rotation: Rotation, stop: threading.Event
) -> None:
    failures = 0
    read_index = 0
    reason: CaptureStopReason | None = None
    try:
        while not stop.is_set():
            frame_read = read_frame_bgr(source, frame_index=read_index)
            read_index += 1
            match frame_read:
                case ReadFailed():
                    failures += 1
                    if failures >= MAX_CONSECUTIVE_READ_FAILURES:
                        reason = CaptureFailed()
                        break
                    continue
                case EndOfStream():
                    reason = CaptureEnded()
                    break
                case FrameIdle():
                    # 新フレーム未着は失敗ではない。失敗カウントを触らず短く待って再 poll。
                    stop.wait(SYPHON_POLL_INTERVAL_S)
                    continue
                case FrameReadyBgr(frame=frame_bgr):
                    failures = 0
                    # 回転はここ(検出より上流)で 1 回だけ。下流は回転を知らない。
                    frame_bgr = rotate_bgr(frame_bgr, rotation)
                case _ as unreachable:
                    assert_never(unreachable)
            with state.cond:
                state.latest_frame = frame_bgr
                state.frame_seq += 1
                state.cond.notify_all()
    except Exception:
        reason = CaptureFailed(reason="capture worker crashed")
        raise
    finally:
        # 正常終了・異常終了のどちらでも render loop を必ず起こす。
        with state.cond:
            state.capture_stopped = reason if reason is not None else CaptureEnded()
            state.cond.notify_all()


def _segmentation_worker(
    state: _SharedState,
    segmenter: SegmenterLike,
    dilate_px: int,
    working_width: int,
    stop: threading.Event,
) -> None:
    last_seq = 0
    try:
        while not stop.is_set():
            with state.cond:
                frame = state.latest_frame
                seq = state.frame_seq
            if frame is None or seq == last_seq:
                stop.wait(SEG_IDLE_WAIT_S)
                continue
            last_seq = seq
            frame_h, frame_w = frame.shape[:2]
            mask = segmenter.person_mask(frame, working_size(frame_w, frame_h, working_width))
            mask = dilate_mask(mask, dilate_px)
            with state.cond:
                state.latest_mask = mask
                state.seg_count += 1
                state.cond.notify_all()
    except Exception:
        with state.cond:
            state.seg_failed = True
            state.cond.notify_all()
        raise


def run_pipeline(
    config: PipelineConfig,
    source: FrameSource,
    sink: FrameSink,
    segmenter: SegmenterLike | None,
) -> int:
    """capture/seg/render の 3 スレッドパイプライン。

    render はメインスレッドで config.render_fps の固定 tick により駆動する(capture の
    到着を待たない)。I/O は構築済みを受け取り、解放は呼び出し側の責務。
    戻り値: 0 = 正常終了(EndOfStream / Ctrl+C)、1 = 異常(read 失敗連続 / seg 死亡)。
    """
    if config.gate_to_persons and segmenter is None:
        raise ValueError("gate_to_persons=True requires a segmenter")
    if config.render_fps <= 0.0:
        raise ValueError("render_fps must be positive")

    state = _SharedState()
    stop = threading.Event()
    capture_thread = threading.Thread(
        target=_capture_worker,
        args=(state, source, config.rotation, stop),
        name="capture",
        daemon=True,
    )
    seg_thread: threading.Thread | None = None
    if config.gate_to_persons and segmenter is not None:
        seg_thread = threading.Thread(
            target=_segmentation_worker,
            args=(state, segmenter, config.mask_dilate_px, config.params.working_width, stop),
            name="segmentation",
            daemon=True,
        )

    meter = FpsMeter(report_interval_s=FPS_REPORT_INTERVAL_S)
    started = time.monotonic()
    frames = 0
    fx_ms_total = 0.0
    interval_fx_ms_total = 0.0
    interval_frame_count = 0
    latest_triangle_count = 0
    exit_code = 0
    interval = 1.0 / config.render_fps
    next_tick = time.monotonic()
    fx_state = PolytraceState()
    capture_thread.start()
    if seg_thread is not None:
        seg_thread.start()
    try:
        while True:
            now = time.monotonic()
            if next_tick > now:
                with state.cond:
                    # capture(30Hz)/seg(~22Hz)の notify は毎回 wait を起こすが、ここでは
                    # 起きるたびに残り時間を再計算して再度 wait し直す — 1 回の notify で
                    # 即座に publish してしまうと render_fps を超えて自走するため
                    # (実測: render-fps=30 指定で ~40fps に張り付く不具合があった)。
                    # stop 系(seg 死亡/capture 停止)の notify だけは述語を False にして
                    # 早期に break できるようにする。
                    while (
                        not state.seg_failed
                        and state.capture_stopped is None
                        and (remaining := next_tick - time.monotonic()) > 0
                    ):
                        state.cond.wait(remaining)
            # 遅延時のスパイラル防止: 1 tick 分までしか「巻き戻し」を許さない。これがない
            # と、一度 fx が重くて tick を大きく踏み外した場合、以降ずっと間隔ゼロで
            # バーストし続けてしまう。
            next_tick = max(next_tick + interval, time.monotonic() - interval)
            with state.cond:
                seg_failed = state.seg_failed
                stopped = state.capture_stopped
                frame = state.latest_frame
                mask = state.latest_mask
            if seg_failed:
                # マスクアプリが検出死亡のまま流し続けるのは事故 — 即終了する
                print("segmentation worker died; stopping")
                exit_code = 1
                break
            if stopped is not None:
                # capture が尽きた/落ちた時点で直ちに終了する(最終フレームの描き切りは
                # しない — tick は常に最新フレームを描いているので取りこぼしはない)。
                match stopped:
                    case CaptureEnded():
                        exit_code = 0
                    case CaptureFailed(reason=fail_reason):
                        print(fail_reason)
                        exit_code = 1
                    case _ as unreachable:
                        assert_never(unreachable)
                break
            if frame is None or not should_publish(config.gate_to_persons, mask):
                # Warm-up hold: まだ描画できるフレーム/マスクが揃っていない。次の tick
                # まで cond.wait 経由で待つので busy-spin にはならない。
                continue
            t0 = time.perf_counter()
            out, latest_triangle_count, fx_state = process_frame(
                frame,
                config.params,
                mask if config.gate_to_persons else None,
                time.monotonic() - started,
                fx_state,
            )
            frame_fx_ms = (time.perf_counter() - t0) * 1000.0
            fx_ms_total += frame_fx_ms
            interval_fx_ms_total += frame_fx_ms
            interval_frame_count += 1
            sink.publish(bgr_to_rgba(out))
            frames += 1
            interval_fps = meter.tick(time.monotonic())
            if interval_fps is not None:
                # tris は triangle_count でシャード数自体の増減を切り分ける診断値
                # (process_frame のドキュメント参照): fx コストが伸びても tris が
                # 一定なら「同じシャード数で遅い」(例: seg スレッドとの GIL 競合)、
                # tris も増えていれば「シャードが増えた」ことによるコスト増だとわかる。
                print(
                    f"fps={interval_fps:.1f} "
                    f"fx={interval_fx_ms_total / interval_frame_count:.1f}ms "
                    f"tris={latest_triangle_count}"
                )
                interval_fx_ms_total = 0.0
                interval_frame_count = 0
    except KeyboardInterrupt:
        print("interrupted, shutting down")
    finally:
        stop.set()
        capture_thread.join(timeout=WORKER_JOIN_TIMEOUT_S)
        if seg_thread is not None:
            seg_thread.join(timeout=WORKER_JOIN_TIMEOUT_S)
        # capture 終了と seg 死亡は非同期に起こり得る。上のループが CaptureEnded を先に
        # 見て抜けた後で seg_failed が立っていた場合でも、join 後の最終状態で必ず上書きする。
        with state.cond:
            if state.seg_failed:
                exit_code = 1

    if frames > 0:
        with state.cond:
            seg_count = state.seg_count
        elapsed = max(time.monotonic() - started, 1e-6)
        print(
            f"frames={frames} fps={meter.summary().mean_fps:.1f} "
            f"fx={fx_ms_total / frames:.1f}ms seg_hz={seg_count / elapsed:.1f}"
        )
    return exit_code
