"""Pure frame representations and helpers: BGR/RGBA conversion, synthetic frames, FPS metering."""

from dataclasses import dataclass
from typing import Literal, assert_never

import cv2
import numpy as np
import numpy.typing as npt
from cv2.typing import MatLike

type BgrFrame = MatLike
type BgraFrame = npt.NDArray[np.uint8]
type RgbaFrame = npt.NDArray[np.uint8]


@dataclass(frozen=True)
class FpsSummary:
    total_frames: int
    mean_fps: float


class FpsMeter:
    """Tracks frame timestamps; reports interval FPS and an overall summary."""

    def __init__(self, report_interval_s: float) -> None:
        self._report_interval_s = report_interval_s
        self._first_tick_at: float | None = None
        self._last_tick_at: float | None = None
        self._last_report_at: float | None = None
        self._frames_since_report = 0
        self._total_frames = 0

    def tick(self, now: float) -> float | None:
        """Record one frame; return the interval FPS when a report is due."""
        self._total_frames += 1
        self._last_tick_at = now
        if self._first_tick_at is None or self._last_report_at is None:
            # The first frame is the timing baseline, not a measured interval.
            self._first_tick_at = now
            self._last_report_at = now
            return None
        self._frames_since_report += 1
        elapsed = now - self._last_report_at
        if elapsed < self._report_interval_s or elapsed <= 0.0:
            return None
        interval_fps = self._frames_since_report / elapsed
        self._frames_since_report = 0
        self._last_report_at = now
        return interval_fps

    def summary(self) -> FpsSummary:
        if self._first_tick_at is None or self._last_tick_at is None:
            return FpsSummary(total_frames=0, mean_fps=0.0)
        elapsed = self._last_tick_at - self._first_tick_at
        if elapsed <= 0.0:
            return FpsSummary(total_frames=self._total_frames, mean_fps=0.0)
        # The first frame opens the window, so N frames span N-1 intervals.
        mean_fps = (self._total_frames - 1) / elapsed
        return FpsSummary(total_frames=self._total_frames, mean_fps=mean_fps)


def bgr_to_rgba(frame: BgrFrame) -> RgbaFrame:
    rgba = cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA)
    return np.ascontiguousarray(rgba, dtype=np.uint8)


def synthetic_rgba_frame(width: int, height: int, phase: int) -> RgbaFrame:
    """Moving-gradient RGBA test frame; `phase` shifts the pattern each frame."""
    columns = ((np.arange(width, dtype=np.int64) + phase) % 256).astype(np.uint8)
    height_span = height - 1 if height > 1 else 1
    rows = (np.arange(height, dtype=np.int64) * 255 // height_span).astype(np.uint8)
    frame = np.empty((height, width, 4), dtype=np.uint8)
    frame[:, :, 0] = columns[np.newaxis, :]
    frame[:, :, 1] = rows[:, np.newaxis]
    frame[:, :, 2] = phase % 256
    frame[:, :, 3] = 255
    return frame


type Rotation = Literal[0, 90, 180, 270]
"""カメラの物理設置向きを補正する時計回りの回転角(度)。0 = 補正なし。"""


def rotate_bgr(frame: BgrFrame, rotation: Rotation) -> BgrFrame:
    match rotation:
        case 0:
            return frame
        case 90:
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        case 180:
            return cv2.rotate(frame, cv2.ROTATE_180)
        case 270:
            return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        case _ as unreachable:
            assert_never(unreachable)
