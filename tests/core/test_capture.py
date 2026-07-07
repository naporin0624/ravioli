import cv2
import numpy as np
import pytest

from ravioli.core.capture import (
    AvfDeviceRecord,
    CameraOpenFailed,
    CameraSource,
    EndOfStream,
    FrameReady,
    FrameReadyBgr,
    ReadFailed,
    SyntheticSource,
    WebcamInfoNamed,
    WebcamInfoProbed,
    _avf_records_to_webcam_infos,
    _dshow_names_to_webcam_infos,
    format_webcam_line,
    open_camera,
    read_frame,
    read_frame_bgr,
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


class TestReadFrameBgrCameraSource:
    def test_successful_read_returns_frame_unconverted(self) -> None:
        # BGR order: channel 0 = 255 (blue), channels 1/2 = 0 — must survive untouched.
        bgr = np.zeros((2, 2, 3), dtype=np.uint8)
        bgr[:, :] = (255, 0, 0)
        source = CameraSource(capture=FakeCaptureDevice([bgr]))

        result = read_frame_bgr(source, frame_index=0)

        assert isinstance(result, FrameReadyBgr)
        assert result.frame.shape == (2, 2, 3)
        assert tuple(int(channel) for channel in result.frame[0, 0]) == (255, 0, 0)

    def test_failed_read_while_still_open_is_read_failed(self) -> None:
        source = CameraSource(
            capture=FakeCaptureDevice([], opened_after_exhausted=True),
        )

        result = read_frame_bgr(source, frame_index=0)

        assert isinstance(result, ReadFailed)

    def test_failed_read_while_closed_is_end_of_stream(self) -> None:
        source = CameraSource(
            capture=FakeCaptureDevice([], opened_after_exhausted=False),
        )

        result = read_frame_bgr(source, frame_index=0)

        assert isinstance(result, EndOfStream)


class TestReadFrameBgrSyntheticSource:
    def test_read_returns_bgr_frame_with_requested_size(self) -> None:
        source = SyntheticSource(width=8, height=6)

        result = read_frame_bgr(source, frame_index=0)

        assert isinstance(result, FrameReadyBgr)
        assert result.frame.shape == (6, 8, 3)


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


class TestWebcamListing:
    def test_format_webcam_line_named(self) -> None:
        info = WebcamInfoNamed(index=1, backend="AVFOUNDATION", name="Logitech StreamCam")
        assert format_webcam_line(info) == "[1] Logitech StreamCam"

    def test_format_webcam_line_probed(self) -> None:
        info = WebcamInfoProbed(index=1, backend="AVFOUNDATION")
        assert format_webcam_line(info) == "[1] backend=AVFOUNDATION"


class TestAvfRecordsToWebcamInfos:
    def test_empty_list_returns_empty_list(self) -> None:
        assert _avf_records_to_webcam_infos([]) == []

    def test_single_record_gets_index_zero(self) -> None:
        records = [AvfDeviceRecord(unique_id="abc", name="Logitech StreamCam")]

        result = _avf_records_to_webcam_infos(records)

        assert result == [
            WebcamInfoNamed(index=0, backend="AVFOUNDATION", name="Logitech StreamCam")
        ]

    def test_records_are_sorted_by_unique_id_ascending(self) -> None:
        records = [
            AvfDeviceRecord(unique_id="zzz", name="Second"),
            AvfDeviceRecord(unique_id="aaa", name="First"),
        ]

        result = _avf_records_to_webcam_infos(records)

        assert result == [
            WebcamInfoNamed(index=0, backend="AVFOUNDATION", name="First"),
            WebcamInfoNamed(index=1, backend="AVFOUNDATION", name="Second"),
        ]

    def test_muxed_records_appended_before_video_sort_takes_effect(self) -> None:
        # Muxed devices are concatenated after video devices before sorting, matching
        # OpenCV's AVFoundation backend enumeration order exactly.
        video = [AvfDeviceRecord(unique_id="mmm", name="Video Device")]
        muxed = [AvfDeviceRecord(unique_id="aaa", name="Muxed Device")]

        result = _avf_records_to_webcam_infos(video + muxed)

        assert result == [
            WebcamInfoNamed(index=0, backend="AVFOUNDATION", name="Muxed Device"),
            WebcamInfoNamed(index=1, backend="AVFOUNDATION", name="Video Device"),
        ]

    def test_matches_live_poc_ordering_on_this_machine(self) -> None:
        records = [
            AvfDeviceRecord(unique_id="0x200000046d0893", name="Logitech StreamCam"),
            AvfDeviceRecord(
                unique_id="6C707041-05AC-0011-0009-000000000001", name="MacBook Proのカメラ"
            ),
            AvfDeviceRecord(
                unique_id="7626645E-4425-469E-9D8B-97E0FA59AC75", name="OBS Virtual Camera"
            ),
            AvfDeviceRecord(
                unique_id="A3E21E5F-08F7-4F05-A7E0-33AC00000001",
                name="‎napochaaanのカメラ",
            ),
        ]

        result = _avf_records_to_webcam_infos(records)

        assert [info.index for info in result] == [0, 1, 2, 3]
        assert [info.name for info in result] == [
            "Logitech StreamCam",
            "MacBook Proのカメラ",
            "OBS Virtual Camera",
            "‎napochaaanのカメラ",
        ]


class TestDshowNamesToWebcamInfos:
    def test_empty_list_returns_empty_list(self) -> None:
        assert _dshow_names_to_webcam_infos([]) == []

    def test_single_name_gets_index_zero(self) -> None:
        result = _dshow_names_to_webcam_infos(["OBS Virtual Camera"])

        assert result == [
            WebcamInfoNamed(index=0, backend="DSHOW", name="OBS Virtual Camera")
        ]

    def test_order_is_preserved_not_sorted(self) -> None:
        # DirectShow's own enumeration order is the cv2 CAP_DSHOW index order;
        # sorting here would misalign names against indices.
        result = _dshow_names_to_webcam_infos(["Zed", "Alpha"])

        assert result == [
            WebcamInfoNamed(index=0, backend="DSHOW", name="Zed"),
            WebcamInfoNamed(index=1, backend="DSHOW", name="Alpha"),
        ]

    def test_three_names_get_sequential_indices_in_order(self) -> None:
        result = _dshow_names_to_webcam_infos(["Cam A", "Cam B", "Cam C"])

        assert result == [
            WebcamInfoNamed(index=0, backend="DSHOW", name="Cam A"),
            WebcamInfoNamed(index=1, backend="DSHOW", name="Cam B"),
            WebcamInfoNamed(index=2, backend="DSHOW", name="Cam C"),
        ]


class FakeVideoCapture:
    """A fake conforming to the slice of cv2.VideoCapture open_camera relies on."""

    def __init__(self) -> None:
        self.set_calls: list[tuple[int, float]] = []

    def isOpened(self) -> bool:  # noqa: N802 - mirrors cv2.VideoCapture
        return True

    def set(self, prop: int, value: float) -> bool:
        self.set_calls.append((prop, value))
        return True

    def release(self) -> None:
        pass


class TestOpenCameraFpsRequest:
    def test_fps_request_is_forwarded(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = FakeVideoCapture()
        monkeypatch.setattr(cv2, "VideoCapture", lambda index, backend: fake)

        result = open_camera(0, fps_request=60.0)

        assert isinstance(result, CameraSource)
        assert (cv2.CAP_PROP_FPS, 60.0) in fake.set_calls

    def test_no_request_sets_nothing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = FakeVideoCapture()
        monkeypatch.setattr(cv2, "VideoCapture", lambda index, backend: fake)

        open_camera(0)

        assert fake.set_calls == []
