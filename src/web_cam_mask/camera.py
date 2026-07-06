import sys
from dataclasses import dataclass

import cv2

MAX_PROBE_INDEX = 10


@dataclass(frozen=True)
class WebcamInfo:
    index: int
    backend: str


def _capture_backend() -> int:
    # AVFoundation is the only camera backend macOS supports reliably;
    # elsewhere let OpenCV pick.
    return cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY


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
