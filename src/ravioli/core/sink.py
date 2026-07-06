"""Output sink: publishes RGBA frames to a platform texture-sharing server.

macOS は Syphon(Metal)、Windows は Spout(SpoutGL/OpenGL) を使う。両プラット
フォーム固有ライブラリは各コードパス内で遅延 import する — こうすることで、
どちらか一方しか入っていない OS でもこのモジュール自体は import できる。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from ravioli.core.frames import RgbaFrame

if TYPE_CHECKING:
    from syphon import SyphonMetalServer, SyphonServerDirectory

RUN_LOOP_PUMP_INTERVAL_S = 0.001


class MetalTexture(Protocol):
    """The slice of the PyObjC MTLTexture surface this module relies on."""

    def width(self) -> int: ...

    def height(self) -> int: ...


class FrameSink(Protocol):
    """A destination frames are published to; owns its own resources until close()."""

    def publish(self, frame_rgba: RgbaFrame) -> None: ...

    def close(self) -> None: ...


def _should_recreate_texture(texture: MetalTexture | None, width: int, height: int) -> bool:
    if texture is None:
        return True
    return texture.width() != width or texture.height() != height


def _ensure_texture(
    texture: MetalTexture | None, device: object, width: int, height: int
) -> MetalTexture:
    if texture is not None and not _should_recreate_texture(texture, width, height):
        return texture
    from syphon.utils.raw import create_mtl_texture  # pyright: ignore[reportMissingTypeStubs]

    created: MetalTexture = create_mtl_texture(device, width, height)
    return created


def _make_run_loop_pump() -> SyphonServerDirectory:
    """Build a helper whose update_run_loop() briefly processes pending Cocoa events.

    Syphon discovery uses distributed notifications: without run-loop iterations the
    server never answers directory announce requests and stays invisible to clients.
    """
    from syphon import SyphonServerDirectory  # pyright: ignore[reportMissingTypeStubs]

    pump = SyphonServerDirectory()
    pump.run_loop_interval = RUN_LOOP_PUMP_INTERVAL_S
    return pump


class SyphonSink:
    """Publishes RGBA frames to a Syphon server, recreating the texture on size change."""

    def __init__(self, server: SyphonMetalServer, flip: bool = True) -> None:
        self._server = server
        self._flip = flip
        self._texture: MetalTexture | None = None
        self._run_loop_pump = _make_run_loop_pump()

    def publish(self, frame_rgba: RgbaFrame) -> None:
        from syphon.utils.numpy import (
            copy_image_to_mtl_texture,  # pyright: ignore[reportMissingTypeStubs]
        )

        height, width = frame_rgba.shape[0], frame_rgba.shape[1]
        self._texture = _ensure_texture(
            self._texture,
            self._server.device,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
            width,
            height,
        )
        copy_image_to_mtl_texture(frame_rgba, self._texture)
        self._server.publish_frame_texture(self._texture, is_flipped=self._flip)
        # Required every publish, not just on discovery: see _make_run_loop_pump.
        self._run_loop_pump.update_run_loop()

    def close(self) -> None:
        self._server.stop()


@dataclass(frozen=True)
class UnsupportedPlatform:
    platform: str


type SinkCreateResult = SyphonSink | UnsupportedPlatform


def create_sink(
    server_name: str, *, flip: bool = True, platform: str = sys.platform
) -> SinkCreateResult:
    if platform != "darwin":
        return UnsupportedPlatform(platform=platform)
    from syphon import SyphonMetalServer  # pyright: ignore[reportMissingTypeStubs]

    server = SyphonMetalServer(server_name)
    return SyphonSink(server=server, flip=flip)
