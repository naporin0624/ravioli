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
    from syphon import (  # pyright: ignore[reportMissingTypeStubs, reportMissingImports]
        SyphonMetalServer,
        SyphonServerDirectory,
    )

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
        from syphon.utils.numpy import (  # pyright: ignore[reportMissingTypeStubs]
            copy_image_to_mtl_texture,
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


class SpoutSenderLike(Protocol):
    """The slice of SpoutGL.SpoutSender surface this module relies on.

    Method names mirror SpoutGL's pybind bindings (camelCase) so a real
    SpoutSender structurally satisfies this Protocol.
    """

    def setSenderName(self, name: str) -> None: ...

    def createOpenGL(self) -> bool: ...

    def sendImage(
        self,
        pixels: RgbaFrame,
        width: int,
        height: int,
        gl_format: int,
        invert: bool,
        host_fbo: int,
    ) -> bool: ...

    def releaseSender(self) -> None: ...

    def closeOpenGL(self) -> bool: ...


class SpoutSink:
    """Publishes RGBA frames to a Spout sender via SpoutGL sendImage.

    The WGL context (created by the caller via createOpenGL) has thread
    affinity, so publish() must run on the same thread that built the sender.
    gl_format is resolved once at construction to avoid importing SpoutGL per
    frame; invert is the sendImage bInvert flag: False keeps a top-left-origin
    RGBA frame upright in a Spout receiver.
    """

    def __init__(self, sender: SpoutSenderLike, *, gl_format: int, invert: bool = False) -> None:
        self._sender = sender
        self._gl_format = gl_format
        self._invert = invert

    def publish(self, frame_rgba: RgbaFrame) -> None:
        height, width = frame_rgba.shape[0], frame_rgba.shape[1]
        self._sender.sendImage(frame_rgba, width, height, self._gl_format, self._invert, 0)

    def close(self) -> None:
        self._sender.releaseSender()
        self._sender.closeOpenGL()


@dataclass(frozen=True)
class UnsupportedPlatform:
    platform: str


type SinkCreateResult = SyphonSink | SpoutSink | UnsupportedPlatform


# SpoutGL は win32-only。macOS では未インストールなので import に reportMissingImports、
# Windows では resolve するがスタブ無しで reportMissingTypeStubs が出る。両方を ignore して
# どちらの OS でも pyright green にする(reportUnnecessaryTypeIgnoreComment は off なので、
# 片方の rule が発火しないプラットフォームでも unnecessary 警告は出ない — 実測確認済み)。
def _open_spout_sink(server_name: str, *, invert: bool) -> SpoutSink:
    import SpoutGL  # pyright: ignore[reportMissingTypeStubs, reportMissingImports]

    sender = SpoutGL.SpoutSender()  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType, reportAttributeAccessIssue]
    # createOpenGL は sendImage の前に、publish と同じスレッド上で呼ぶ必要がある。
    if not sender.createOpenGL():  # pyright: ignore[reportUnknownMemberType]
        sender.closeOpenGL()  # pyright: ignore[reportUnknownMemberType]
        raise RuntimeError(
            "SpoutGL createOpenGL() failed: no usable OpenGL/WGL context. "
            "Spout output is unavailable on this machine."
        )
    sender.setSenderName(server_name)  # pyright: ignore[reportUnknownMemberType]
    gl_rgba: int = SpoutGL.enums.GL_RGBA  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType, reportAttributeAccessIssue]
    return SpoutSink(sender=sender, gl_format=gl_rgba, invert=invert)  # pyright: ignore[reportUnknownArgumentType]


def create_sink(
    server_name: str, *, flip: bool = True, platform: str = sys.platform
) -> SinkCreateResult:
    if platform == "darwin":
        from syphon import SyphonMetalServer  # pyright: ignore[reportMissingTypeStubs]

        server = SyphonMetalServer(server_name)
        return SyphonSink(server=server, flip=flip)
    if platform == "win32":
        # flip(=Syphon 基準の「正立にする」) を Spout の bInvert 意味へ変換。
        # PoC6 で invert=False が正立と確定 → flip=True を invert=False に対応させる。
        return _open_spout_sink(server_name, invert=not flip)
    return UnsupportedPlatform(platform=platform)
