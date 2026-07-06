"""Threaded mask pipeline: capture / segmentation / render, all latest-wins.

- capture スレッド: ブロッキング read 専任。最新フレームスロットを更新して notify。
- seg スレッド: 最新フレームを自分のペースでセグメント(処理中に来たフレームは捨てる)。
- render loop(メインスレッド): 新フレームを待って fx + publish。read を待たないので
  上限は fx コスト — 60fps ストレッチの根拠。
実行は常に無期限。KeyboardInterrupt が唯一の正常な対話的終了。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Protocol, assert_never

import cv2
import numpy as np
import numpy.typing as npt
from cv2.typing import MatLike

from web_cam_mask.core.capture import (
    EndOfStream,
    FrameReady,
    FrameSource,
    ReadFailed,
    read_frame,
)
from web_cam_mask.core.detection import dilate_mask
from web_cam_mask.core.effects.polytrace import PolytraceParams, process_frame, working_size
from web_cam_mask.core.frames import FpsMeter, bgr_to_rgba
from web_cam_mask.core.sink import FrameSink

MAX_CONSECUTIVE_READ_FAILURES = 30
FPS_REPORT_INTERVAL_S = 2.0
SEG_IDLE_WAIT_S = 0.005
RENDER_WAIT_TIMEOUT_S = 0.5
WORKER_JOIN_TIMEOUT_S = 1.0
DEFAULT_MASK_DILATE_PX = 2


class SegmenterLike(Protocol):
    def person_mask(
        self, frame_bgr: MatLike, out_size: tuple[int, int]
    ) -> npt.NDArray[np.uint8]: ...


@dataclass(frozen=True)
class PipelineConfig:
    camera_index: int
    server_name: str = "web-cam-mask"
    params: PolytraceParams = field(default_factory=PolytraceParams)
    gate_to_persons: bool = True
    mask_dilate_px: int = DEFAULT_MASK_DILATE_PX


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


def _capture_worker(state: _SharedState, source: FrameSource, stop: threading.Event) -> None:
    failures = 0
    read_index = 0
    reason: CaptureStopReason | None = None
    try:
        while not stop.is_set():
            frame_read = read_frame(source, frame_index=read_index)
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
                case FrameReady(frame=frame_rgba):
                    failures = 0
                case _ as unreachable:
                    assert_never(unreachable)
            frame_bgr = cv2.cvtColor(frame_rgba, cv2.COLOR_RGBA2BGR)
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

    I/O は構築済みを受け取り、解放は呼び出し側の責務。
    戻り値: 0 = 正常終了(EndOfStream / Ctrl+C)、1 = 異常(read 失敗連続 / seg 死亡)。
    """
    if config.gate_to_persons and segmenter is None:
        raise ValueError("gate_to_persons=True requires a segmenter")

    state = _SharedState()
    stop = threading.Event()
    capture_thread = threading.Thread(
        target=_capture_worker, args=(state, source, stop), name="capture", daemon=True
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
    last_rendered_seq = 0
    capture_thread.start()
    if seg_thread is not None:
        seg_thread.start()
    try:
        while True:
            with state.cond:
                state.cond.wait_for(
                    lambda rendered=last_rendered_seq: (
                        state.frame_seq != rendered
                        or state.capture_stopped is not None
                        or state.seg_failed
                    ),
                    timeout=RENDER_WAIT_TIMEOUT_S,
                )
                seg_failed = state.seg_failed
                stopped = state.capture_stopped
                frame = state.latest_frame
                seq = state.frame_seq
                mask = state.latest_mask
            if seg_failed:
                # マスクアプリが検出死亡のまま流し続けるのは事故 — 即終了する
                print("segmentation worker died; stopping")
                exit_code = 1
                break
            if seq == last_rendered_seq:
                if stopped is None:
                    continue  # wait timeout — まだ何も来ていない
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
                # Warm-up hold: this frame is newer than last_rendered_seq but has no
                # mask yet. Do NOT advance last_rendered_seq — otherwise the very last
                # frame before capture stops would be marked "seen" without ever being
                # published, and no future frame would arrive to trigger a retry.
                # The short wait covers both phases of warm-up: while a pending frame
                # is unpublishable the wait_for predicate above stays true (frame_seq
                # already differs; after capture stops, capture_stopped too), so
                # wait_for returns instantly and this loop would otherwise busy-spin
                # at full CPU — right when the segmenter runs its slowest first
                # inference. Seg's notify_all on mask arrival wakes it early.
                with state.cond:
                    state.cond.wait(SEG_IDLE_WAIT_S)
                continue
            last_rendered_seq = seq
            t0 = time.perf_counter()
            out, latest_triangle_count = process_frame(
                frame,
                config.params,
                mask if config.gate_to_persons else None,
                time.monotonic() - started,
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
