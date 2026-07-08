"""Frame sources: Syphon receive and a synthetic test pattern, as a tagged union."""

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, assert_never

import cv2

from ravioli.core.frames import BgraFrame, BgrFrame, RgbaFrame, bgr_to_rgba, synthetic_rgba_frame
from ravioli.core.syphon_runtime import RunLoopPump, make_run_loop_pump

SYNTHETIC_FRAME_INTERVAL_S = 1.0 / 60.0


@dataclass(frozen=True)
class SyntheticSource:
    width: int
    height: int


class SyphonClientLike(Protocol):
    """The slice of syphon.SyphonMetalClient this module relies on (fakeable in tests).

    is_valid / has_new_frame / new_frame_image はすべて @property、stop のみメソッド。
    """

    @property
    def is_valid(self) -> bool: ...

    @property
    def has_new_frame(self) -> bool: ...

    @property
    def new_frame_image(self) -> object: ...

    def stop(self) -> None: ...


@dataclass(frozen=True, kw_only=True)
class SyphonSource:
    client: SyphonClientLike
    pump: RunLoopPump


type FrameSource = SyntheticSource | SyphonSource


@dataclass(frozen=True, kw_only=True)
class SyphonServerInfo:
    """発見された Syphon サーバー1件を、表示・選択に要る純粋フィールドだけに落としたもの。"""

    index: int
    uuid: str
    name: str
    app_name: str


@dataclass(frozen=True, kw_only=True)
class SyphonNotFound:
    name: str


type SyphonOpenResult = SyphonSource | SyphonNotFound

SERVER_DISCOVERY_INTERVAL_S = 0.05
_UUID_KEY = "SyphonServerDescriptionUUIDKey"
_NAME_KEY = "SyphonServerDescriptionNameKey"
_APP_NAME_KEY = "SyphonServerDescriptionAppNameKey"


class RawServerDescription(Protocol):
    """発見結果の生 ObjC dict の、名前付けに使う `.get(key)` だけ（poc1 と同型）。"""

    def get(self, key: str) -> object: ...


def _description_string(raw: RawServerDescription, key: str) -> str:
    value = raw.get(key)
    return "" if value is None else str(value)


def _descriptions_to_infos(raws: Sequence[RawServerDescription]) -> list[SyphonServerInfo]:
    return [
        SyphonServerInfo(
            index=index,
            uuid=_description_string(raw, _UUID_KEY),
            name=_description_string(raw, _NAME_KEY),
            app_name=_description_string(raw, _APP_NAME_KEY),
        )
        for index, raw in enumerate(raws)
    ]


def format_source_line(info: SyphonServerInfo) -> str:
    return f"[{info.index}] {info.app_name} / {info.name}"


def _raw_server_descriptions() -> list[RawServerDescription]:
    """darwin 専用: 実行中 Syphon サーバーの生 ObjC description を返す。

    syphon-python 0.1.1 の `.servers` は icon 無しサーバー(Python 製 publisher 等)で
    KeyError になる(obs 30062)。private ObjC ブリッジを直接読んで回避する(poc1 と同じ)。
    テストはこの関数を差し替えて syphon を触らずに検証する。
    """
    from syphon import SyphonServerDirectory  # pyright: ignore[reportMissingTypeStubs]

    directory = SyphonServerDirectory()
    directory.run_loop_interval = SERVER_DISCOVERY_INTERVAL_S
    directory.update_run_loop()
    raw_directory = directory._syphonServerDirectoryObjC.sharedDirectory()  # pyright: ignore[reportPrivateUsage, reportUnknownMemberType, reportUnknownVariableType, reportAttributeAccessIssue]
    servers: list[RawServerDescription] = list(raw_directory.servers())  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]
    return servers


def list_syphon_servers() -> list[SyphonServerInfo]:
    return _descriptions_to_infos(_raw_server_descriptions())


def _build_metal_client(raw: RawServerDescription) -> SyphonClientLike:
    """darwin 専用: 生 description から SyphonMetalClient を組み立てる。テストは差し替える。

    `.servers` KeyError を避けるため SyphonServerDescription を手組みする(icon=None、
    raw=生 dict)。SyphonMetalClient は description.raw のみ参照する(client.py 実装確認済み)。
    """
    from syphon import (  # pyright: ignore[reportMissingTypeStubs]
        SyphonMetalClient,
        SyphonServerDescription,
    )

    description = SyphonServerDescription(
        _description_string(raw, _UUID_KEY),
        _description_string(raw, _NAME_KEY),
        _description_string(raw, _APP_NAME_KEY),
        None,  # icon: 受信では不要
        raw,
    )
    client: SyphonClientLike = SyphonMetalClient(description)
    return client


def open_syphon_source(server_name: str) -> SyphonOpenResult:
    raws = _raw_server_descriptions()
    matches = [raw for raw in raws if _description_string(raw, _NAME_KEY) == server_name]
    if len(matches) == 0:
        return SyphonNotFound(name=server_name)
    return SyphonSource(client=_build_metal_client(matches[0]), pump=make_run_loop_pump())


@dataclass(frozen=True)
class FrameReady:
    frame: RgbaFrame


@dataclass(frozen=True)
class FrameReadyBgr:
    frame: BgrFrame


@dataclass(frozen=True)
class EndOfStream:
    pass


@dataclass(frozen=True)
class ReadFailed:
    pass


@dataclass(frozen=True)
class FrameIdle:
    """ソースは生きているが新フレームがまだ届いていない — 失敗ではない。"""


type FrameRead = FrameReady | EndOfStream | ReadFailed | FrameIdle
type FrameReadBgr = FrameReadyBgr | EndOfStream | ReadFailed | FrameIdle


def _texture_to_bgra(texture: object) -> BgraFrame:
    """MTLTexture を numpy に読み出す。Syphon の IOSurface 転送は受信側に BGRA を渡すので、
    copy_mtl_texture_to_image の生バイト reshape 出力は実質 BGRA(PoC0 で pixelFormat=BGRA8Unorm
    を確認)。実 syphon 変換はここでのみ遅延 import する。
    """
    from syphon.utils.numpy import (  # pyright: ignore[reportMissingTypeStubs]
        copy_mtl_texture_to_image,
    )

    bgra: BgraFrame = copy_mtl_texture_to_image(texture)
    return bgra


def read_frame_bgr(source: FrameSource, frame_index: int) -> FrameReadBgr:
    """Same union shape as `read_frame`, but `FrameReadyBgr.frame` is BGR — no conversion
    on the Syphon path. Callers that need RGBA (e.g. the Syphon-facing preview) convert
    themselves; the capture worker's hot path no longer pays for a conversion it discards.
    """
    match source:
        case SyntheticSource(width=width, height=height):
            # Synthetic frames pace themselves, since nothing upstream blocks the loop.
            time.sleep(SYNTHETIC_FRAME_INTERVAL_S)
            rgba = synthetic_rgba_frame(width, height, frame_index)
            return FrameReadyBgr(frame=cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR))
        case SyphonSource(client=client, pump=pump):
            pump.update_run_loop()
            if not client.is_valid:
                return EndOfStream()
            if not client.has_new_frame:
                return FrameIdle()
            bgra = _texture_to_bgra(client.new_frame_image)
            bgr = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
            # Metal readback は top-left 原点で numpy(bottom-left)に対し上下反転する。
            return FrameReadyBgr(frame=cv2.flip(bgr, 0))
        case _ as unreachable:
            assert_never(unreachable)


def read_frame(source: FrameSource, frame_index: int) -> FrameRead:
    result = read_frame_bgr(source, frame_index)
    match result:
        case FrameReadyBgr(frame=frame_bgr):
            return FrameReady(frame=bgr_to_rgba(frame_bgr))
        case EndOfStream() | ReadFailed() | FrameIdle():
            return result
        case _ as unreachable:
            assert_never(unreachable)


def release_source(source: FrameSource) -> None:
    match source:
        case SyntheticSource():
            pass
        case SyphonSource(client=client):
            client.stop()
        case _ as unreachable:
            assert_never(unreachable)
