import numpy as np

from ravioli.core.sink import (
    SpoutSink,
    UnsupportedPlatform,
    _should_recreate_texture,
    create_sink,
)


class FakeMetalTexture:
    def __init__(self, width: int, height: int) -> None:
        self._width = width
        self._height = height

    def width(self) -> int:
        return self._width

    def height(self) -> int:
        return self._height


class TestShouldRecreateTexture:
    def test_none_texture_needs_creation(self) -> None:
        assert _should_recreate_texture(None, width=100, height=50) is True

    def test_same_size_does_not_need_recreation(self) -> None:
        texture = FakeMetalTexture(width=100, height=50)
        assert _should_recreate_texture(texture, width=100, height=50) is False

    def test_width_change_needs_recreation(self) -> None:
        texture = FakeMetalTexture(width=100, height=50)
        assert _should_recreate_texture(texture, width=200, height=50) is True

    def test_height_change_needs_recreation(self) -> None:
        texture = FakeMetalTexture(width=100, height=50)
        assert _should_recreate_texture(texture, width=100, height=75) is True


class TestCreateSink:
    def test_non_darwin_platform_is_unsupported(self) -> None:
        result = create_sink("test-server", platform="linux")

        assert isinstance(result, UnsupportedPlatform)
        assert result.platform == "linux"

    def test_win32_platform_creates_spout_sink(self, monkeypatch) -> None:  # noqa: ANN001
        import ravioli.core.sink as sink_module

        captured: dict[str, object] = {}

        def fake_open(server_name: str, *, invert: bool) -> SpoutSink:
            captured["server_name"] = server_name
            captured["invert"] = invert
            return SpoutSink(sender=FakeSpoutSender(), gl_format=6408, invert=invert)

        monkeypatch.setattr(sink_module, "_open_spout_sink", fake_open)

        result = create_sink("test-server", platform="win32", flip=True)

        assert isinstance(result, SpoutSink)
        assert captured == {"server_name": "test-server", "invert": False}

    def test_other_platform_still_unsupported(self) -> None:
        result = create_sink("test-server", platform="linux")

        assert isinstance(result, UnsupportedPlatform)
        assert result.platform == "linux"


class TestModuleImportsWithoutSyphon:
    def test_module_exposes_public_api(self) -> None:
        import ravioli.core.sink as sink_module

        assert hasattr(sink_module, "create_sink")
        assert hasattr(sink_module, "SyphonSink")
        assert hasattr(sink_module, "UnsupportedPlatform")


class FakeSpoutSender:
    def __init__(self) -> None:
        self.name: str | None = None
        self.created = False
        self.closed = False
        self.released = False
        self.calls: list[str] = []
        self.send_args: list[tuple[int, int, int, bool, int]] = []

    def setSenderName(self, name: str) -> None:
        self.name = name

    def createOpenGL(self) -> bool:
        self.created = True
        self.calls.append("createOpenGL")
        return True

    def sendImage(
        self,
        pixels: object,
        width: int,
        height: int,
        gl_format: int,
        invert: bool,
        host_fbo: int,
    ) -> bool:
        self.send_args.append((width, height, gl_format, invert, host_fbo))
        return True

    def releaseSender(self) -> None:
        self.released = True
        self.calls.append("releaseSender")

    def closeOpenGL(self) -> bool:
        self.closed = True
        self.calls.append("closeOpenGL")
        return True


class TestSpoutSink:
    def test_publish_sends_image_with_frame_dimensions(self) -> None:
        sender = FakeSpoutSender()
        sink = SpoutSink(sender=sender, gl_format=6408, invert=False)
        frame = np.zeros((50, 100, 4), dtype=np.uint8)  # H=50, W=100, RGBA

        sink.publish(frame)

        assert sender.send_args == [(100, 50, 6408, False, 0)]

    def test_publish_forwards_invert_flag(self) -> None:
        sender = FakeSpoutSender()
        sink = SpoutSink(sender=sender, gl_format=6408, invert=True)
        frame = np.zeros((8, 8, 4), dtype=np.uint8)

        sink.publish(frame)

        assert sender.send_args[0][3] is True

    def test_close_releases_then_closes_context(self) -> None:
        sender = FakeSpoutSender()
        sink = SpoutSink(sender=sender, gl_format=6408)

        sink.close()

        assert sender.calls == ["releaseSender", "closeOpenGL"]
