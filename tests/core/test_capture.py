import numpy as np
import pytest

from ravioli.core.capture import (
    EndOfStream,
    FrameIdle,
    FrameReady,
    FrameReadyBgr,
    SyntheticSource,
    SyphonNotFound,
    SyphonServerInfo,
    SyphonSource,
    _descriptions_to_infos,
    format_source_line,
    list_syphon_servers,
    open_syphon_source,
    read_frame,
    read_frame_bgr,
    release_source,
)


class TestReadFrameSyntheticSource:
    def test_read_returns_frame_ready_with_requested_size(self) -> None:
        source = SyntheticSource(width=8, height=6)

        result = read_frame(source, frame_index=0)

        assert isinstance(result, FrameReady)
        assert result.frame.shape == (6, 8, 4)


class TestReadFrameBgrSyntheticSource:
    def test_read_returns_bgr_frame_with_requested_size(self) -> None:
        source = SyntheticSource(width=8, height=6)

        result = read_frame_bgr(source, frame_index=0)

        assert isinstance(result, FrameReadyBgr)
        assert result.frame.shape == (6, 8, 3)


class TestReleaseSource:
    def test_synthetic_source_is_a_no_op(self) -> None:
        # Must not raise.
        release_source(SyntheticSource(width=4, height=4))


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

        assert open_syphon_source("nope") == SyphonNotFound(name="nope")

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
