import numpy as np

from web_cam_mask.core.capture import (
    CameraOpenFailed,
    CameraSource,
    EndOfStream,
    FrameReady,
    ReadFailed,
    SyntheticSource,
    read_frame,
    release_source,
)


class FakeCaptureDevice:
    """A fake conforming to the CaptureDevice protocol, for hardware-free tests."""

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


class TestReadFrameCameraSource:
    def test_successful_read_returns_frame_ready(self) -> None:
        bgr = np.zeros((2, 2, 3), dtype=np.uint8)
        source = CameraSource(capture=FakeCaptureDevice([bgr]))

        result = read_frame(source, frame_index=0)

        assert isinstance(result, FrameReady)
        assert result.frame.shape == (2, 2, 4)

    def test_failed_read_while_still_open_is_read_failed(self) -> None:
        source = CameraSource(
            capture=FakeCaptureDevice([], opened_after_exhausted=True),
        )

        result = read_frame(source, frame_index=0)

        assert isinstance(result, ReadFailed)

    def test_failed_read_while_closed_is_end_of_stream(self) -> None:
        source = CameraSource(
            capture=FakeCaptureDevice([], opened_after_exhausted=False),
        )

        result = read_frame(source, frame_index=0)

        assert isinstance(result, EndOfStream)


class TestReadFrameSyntheticSource:
    def test_read_returns_frame_ready_with_requested_size(self) -> None:
        source = SyntheticSource(width=8, height=6)

        result = read_frame(source, frame_index=0)

        assert isinstance(result, FrameReady)
        assert result.frame.shape == (6, 8, 4)


class TestReleaseSource:
    def test_camera_source_releases_capture(self) -> None:
        capture = FakeCaptureDevice([])
        source = CameraSource(capture=capture)

        release_source(source)

        assert capture.released

    def test_synthetic_source_is_a_no_op(self) -> None:
        # Must not raise.
        release_source(SyntheticSource(width=4, height=4))


class TestOpenCamera:
    def test_camera_open_failed_is_distinct_from_camera_source(self) -> None:
        failed = CameraOpenFailed(index=7)
        assert failed.index == 7
