import cv2
import numpy as np
import pytest

from ravioli.core.capture import (
    AvfDeviceRecord,
    CameraOpenFailed,
    CameraSource,
    EndOfStream,
    FrameIdle,
    FrameReady,
    FrameReadyBgr,
    ReadFailed,
    SyntheticSource,
    SyphonServerInfo,
    SyphonServerNotFound,
    SyphonSource,
    WebcamInfoNamed,
    WebcamInfoProbed,
    _avf_records_to_webcam_infos,
    _descriptions_to_infos,
    _dshow_names_to_webcam_infos,
    format_source_line,
    format_webcam_line,
    list_syphon_servers,
    open_camera,
    open_syphon_source,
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

        assert result == [WebcamInfoNamed(index=0, backend="DSHOW", name="OBS Virtual Camera")]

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


class FakeRunLoopPump:
    def __init__(self) -> None:
        self.pumped = 0

    def update_run_loop(self) -> None:
        self.pumped += 1


class FakeSyphonClient:
    """SyphonClientLike に構造的に一致するフェイク。new_frame_image は RGBA を返す。"""

    def __init__(
        self,
        *,
        frames: list[np.ndarray],
        valid: bool = True,
    ) -> None:
        self._frames = frames
        self._index = 0
        self._valid = valid
        self.stopped = False

    @property
    def is_valid(self) -> bool:
        return self._valid

    @property
    def has_new_frame(self) -> bool:
        return self._index < len(self._frames)

    @property
    def new_frame_image(self) -> object:
        frame = self._frames[self._index]
        self._index += 1
        return frame

    def stop(self) -> None:
        self.stopped = True


def _bgra(bgr: tuple[int, int, int]) -> np.ndarray:
    """PoC0 実測: Syphon 受信テクスチャの readback は BGRA バイト順。フェイクもそれに倣う。"""
    frame = np.zeros((2, 2, 4), dtype=np.uint8)
    frame[:, :, 0], frame[:, :, 1], frame[:, :, 2] = bgr
    frame[:, :, 3] = 255
    return frame


def _identity_texture_to_bgra(monkeypatch: pytest.MonkeyPatch) -> None:
    # 実 MTLTexture 変換の代わりに、フェイクが返す ndarray をそのまま BGRA とみなす。
    monkeypatch.setattr("ravioli.core.capture._texture_to_bgra", lambda texture: texture)


class TestReadFrameBgrSyphonSource:
    def test_new_frame_preserves_bgr_channels(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _identity_texture_to_bgra(monkeypatch)
        # 受信 BGRA(B=0,G=0,R=255) → パイプライン BGR(0,0,255)。色反転しないこと。
        client = FakeSyphonClient(frames=[_bgra((0, 0, 255))])
        source = SyphonSource(client=client, pump=FakeRunLoopPump())

        result = read_frame_bgr(source, frame_index=0)

        assert isinstance(result, FrameReadyBgr)
        assert result.frame.shape == (2, 2, 3)
        assert tuple(int(c) for c in result.frame[0, 0]) == (0, 0, 255)

    def test_frame_is_vertically_flipped(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # PoC0/obs27042: Metal readback は上下反転。受信入口で戻すので、受信テクスチャの
        # 先頭行(top)は出力では末尾行(bottom)に来る。
        _identity_texture_to_bgra(monkeypatch)
        bgra = np.zeros((2, 2, 4), dtype=np.uint8)
        bgra[0, :] = (10, 10, 10, 255)  # top row
        bgra[1, :] = (200, 200, 200, 255)  # bottom row
        source = SyphonSource(client=FakeSyphonClient(frames=[bgra]), pump=FakeRunLoopPump())

        result = read_frame_bgr(source, frame_index=0)

        assert isinstance(result, FrameReadyBgr)
        # flip 後: 出力 top 行は受信 bottom 行(200)
        assert int(result.frame[0, 0, 0]) == 200
        assert int(result.frame[1, 0, 0]) == 10

    def test_no_new_frame_is_frame_idle(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _identity_texture_to_bgra(monkeypatch)
        source = SyphonSource(client=FakeSyphonClient(frames=[]), pump=FakeRunLoopPump())

        assert isinstance(read_frame_bgr(source, frame_index=0), FrameIdle)

    def test_invalid_client_is_end_of_stream(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _identity_texture_to_bgra(monkeypatch)
        source = SyphonSource(
            client=FakeSyphonClient(frames=[], valid=False), pump=FakeRunLoopPump()
        )

        assert isinstance(read_frame_bgr(source, frame_index=0), EndOfStream)

    def test_pump_is_updated_each_read(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _identity_texture_to_bgra(monkeypatch)
        pump = FakeRunLoopPump()
        source = SyphonSource(client=FakeSyphonClient(frames=[]), pump=pump)

        read_frame_bgr(source, frame_index=0)

        assert pump.pumped == 1


class TestReadFrameSyphonSource:
    def test_new_frame_returns_rgba_frame_ready(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _identity_texture_to_bgra(monkeypatch)
        source = SyphonSource(
            client=FakeSyphonClient(frames=[_bgra((0, 255, 0))]), pump=FakeRunLoopPump()
        )

        result = read_frame(source, frame_index=0)

        assert isinstance(result, FrameReady)
        assert result.frame.shape == (2, 2, 4)

    def test_no_new_frame_is_frame_idle(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _identity_texture_to_bgra(monkeypatch)
        source = SyphonSource(client=FakeSyphonClient(frames=[]), pump=FakeRunLoopPump())

        assert isinstance(read_frame(source, frame_index=0), FrameIdle)


class TestReleaseSyphonSource:
    def test_release_stops_client(self) -> None:
        client = FakeSyphonClient(frames=[])
        release_source(SyphonSource(client=client, pump=FakeRunLoopPump()))

        assert client.stopped


class FakeRawDescription:
    """poc1 の RawServerDescription(.get(key)->object) に構造的に一致するフェイク生 dict。"""

    def __init__(self, *, uuid: str, name: str, app_name: str) -> None:
        self._data = {
            "SyphonServerDescriptionUUIDKey": uuid,
            "SyphonServerDescriptionNameKey": name,
            "SyphonServerDescriptionAppNameKey": app_name,
        }

    def get(self, key: str) -> object:
        return self._data.get(key)


class TestDescriptionsToInfos:
    def test_empty_returns_empty(self) -> None:
        assert _descriptions_to_infos([]) == []

    def test_maps_keys_with_sequential_indices(self) -> None:
        raws = [
            FakeRawDescription(uuid="u0", name="Main", app_name="OBS"),
            FakeRawDescription(uuid="u1", name="Cam", app_name="gemelli"),
        ]

        result = _descriptions_to_infos(raws)

        assert result == [
            SyphonServerInfo(index=0, uuid="u0", name="Main", app_name="OBS"),
            SyphonServerInfo(index=1, uuid="u1", name="Cam", app_name="gemelli"),
        ]

    def test_missing_key_becomes_empty_string(self) -> None:
        class Bare:
            def get(self, key: str) -> object:
                return None

        assert _descriptions_to_infos([Bare()]) == [
            SyphonServerInfo(index=0, uuid="", name="", app_name="")
        ]


class TestFormatSourceLine:
    def test_shows_index_app_and_name(self) -> None:
        info = SyphonServerInfo(index=2, uuid="u", name="Main", app_name="OBS")
        assert format_source_line(info) == "[2] OBS / Main"


class TestListSyphonServers:
    def test_maps_raw_descriptions_to_infos(self, monkeypatch: pytest.MonkeyPatch) -> None:
        raws = [FakeRawDescription(uuid="u0", name="Main", app_name="OBS")]
        monkeypatch.setattr("ravioli.core.capture._raw_server_descriptions", lambda: raws)

        result = list_syphon_servers()

        assert result == [SyphonServerInfo(index=0, uuid="u0", name="Main", app_name="OBS")]


class TestOpenSyphonSource:
    def test_not_found_when_no_matching_name(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("ravioli.core.capture._raw_server_descriptions", lambda: [])

        assert open_syphon_source("nope") == SyphonServerNotFound(name="nope")

    def test_first_match_builds_source(self, monkeypatch: pytest.MonkeyPatch) -> None:
        raws = [
            FakeRawDescription(uuid="u0", name="Main", app_name="A"),
            FakeRawDescription(uuid="u1", name="Main", app_name="B"),
        ]
        monkeypatch.setattr("ravioli.core.capture._raw_server_descriptions", lambda: raws)
        built: dict[str, object] = {}
        monkeypatch.setattr(
            "ravioli.core.capture._build_metal_client",
            lambda raw: built.setdefault("raw", raw) or object(),
        )
        monkeypatch.setattr("ravioli.core.capture.make_run_loop_pump", lambda: FakeRunLoopPump())

        result = open_syphon_source("Main")

        assert isinstance(result, SyphonSource)
        assert built["raw"] is raws[0]  # 先頭一致
