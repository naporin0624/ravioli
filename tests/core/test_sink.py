from ravioli.core.sink import UnsupportedPlatform, _should_recreate_texture, create_sink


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


class TestModuleImportsWithoutSyphon:
    def test_module_exposes_public_api(self) -> None:
        import ravioli.core.sink as sink_module

        assert hasattr(sink_module, "create_sink")
        assert hasattr(sink_module, "SyphonSink")
        assert hasattr(sink_module, "UnsupportedPlatform")
