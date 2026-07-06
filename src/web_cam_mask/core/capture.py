"""Frame sources: live camera capture and a synthetic test pattern, as a tagged union."""

import sys
import time
from dataclasses import dataclass
from typing import Protocol, assert_never

import cv2
from cv2.typing import MatLike

from web_cam_mask.core.frames import RgbaFrame, bgr_to_rgba, synthetic_rgba_frame

SYNTHETIC_FRAME_INTERVAL_S = 1.0 / 60.0


class CaptureDevice(Protocol):
    """The slice of cv2.VideoCapture this module relies on (fakeable in tests)."""

    def read(self) -> tuple[bool, MatLike]: ...

    def isOpened(self) -> bool: ...  # noqa: N802 - mirrors cv2.VideoCapture's method name

    def release(self) -> None: ...


@dataclass(frozen=True)
class CameraSource:
    capture: CaptureDevice


@dataclass(frozen=True)
class SyntheticSource:
    width: int
    height: int


type FrameSource = CameraSource | SyntheticSource


@dataclass(frozen=True)
class CameraOpenFailed:
    index: int


type CameraOpenResult = CameraSource | CameraOpenFailed


def _capture_backend() -> int:
    # AVFoundation is the only camera backend macOS supports reliably;
    # elsewhere let OpenCV pick.
    return cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY


def open_camera(index: int, fps_request: float | None = None) -> CameraOpenResult:
    backend = _capture_backend()
    capture = cv2.VideoCapture(index, backend)
    if not capture.isOpened():
        capture.release()
        return CameraOpenFailed(index=index)
    if fps_request is not None:
        # Best-effort: if the camera doesn't support the requested fps, it
        # silently keeps its default rate.
        capture.set(cv2.CAP_PROP_FPS, fps_request)
    return CameraSource(capture=capture)


MAX_PROBE_INDEX = 10


@dataclass(frozen=True)
class WebcamInfo:
    index: int
    backend: str


def _probe_index(index: int, backend: int) -> WebcamInfo | None:
    capture = cv2.VideoCapture(index, backend)
    try:
        if not capture.isOpened():
            return None
        return WebcamInfo(index=index, backend=capture.getBackendName())
    finally:
        capture.release()


def list_webcams(max_index: int = MAX_PROBE_INDEX) -> list[WebcamInfo]:
    backend = _capture_backend()
    found: list[WebcamInfo] = []
    for index in range(max_index):
        info = _probe_index(index, backend)
        if info is not None:
            found.append(info)
    return found


def format_webcam_line(info: WebcamInfo) -> str:
    return f"[{info.index}] backend={info.backend}"


@dataclass(frozen=True)
class FrameReady:
    frame: RgbaFrame


@dataclass(frozen=True)
class EndOfStream:
    pass


@dataclass(frozen=True)
class ReadFailed:
    pass


type FrameRead = FrameReady | EndOfStream | ReadFailed


def read_frame(source: FrameSource, frame_index: int) -> FrameRead:
    match source:
        case CameraSource(capture=capture):
            ok, frame = capture.read()
            if ok:
                return FrameReady(frame=bgr_to_rgba(frame))
            # A camera whose read failed but is still reported open is a transient
            # glitch; once it reports closed, the stream is genuinely finished.
            if not capture.isOpened():
                return EndOfStream()
            return ReadFailed()
        case SyntheticSource(width=width, height=height):
            # Camera reads block at the sensor rate; synthetic frames pace themselves.
            time.sleep(SYNTHETIC_FRAME_INTERVAL_S)
            return FrameReady(frame=synthetic_rgba_frame(width, height, frame_index))
        case _ as unreachable:
            assert_never(unreachable)


def release_source(source: FrameSource) -> None:
    match source:
        case CameraSource(capture=capture):
            capture.release()
        case SyntheticSource():
            pass
        case _ as unreachable:
            assert_never(unreachable)
