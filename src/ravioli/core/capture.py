"""Frame sources: live camera capture and a synthetic test pattern, as a tagged union."""

import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, assert_never

import cv2
from cv2.typing import MatLike

from ravioli.core.frames import BgraFrame, BgrFrame, RgbaFrame, bgr_to_rgba, synthetic_rgba_frame
from ravioli.core.syphon_runtime import RunLoopPump, make_run_loop_pump

SYNTHETIC_FRAME_INTERVAL_S = 1.0 / 60.0


class CaptureDevice(Protocol):
    """The slice of cv2.VideoCapture this module relies on (fakeable in tests)."""

    def read(self) -> tuple[bool, MatLike]: ...

    def isOpened(self) -> bool: ...  # noqa: N802 - mirrors cv2.VideoCapture's method name

    def release(self) -> None: ...


@dataclass(frozen=True)
class CameraSource:
    capture: CaptureDevice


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


type FrameSource = CameraSource | SyntheticSource | SyphonSource


@dataclass(frozen=True, kw_only=True)
class SyphonServerInfo:
    """発見された Syphon サーバー1件を、表示・選択に要る純粋フィールドだけに落としたもの。"""

    index: int
    uuid: str
    name: str
    app_name: str


@dataclass(frozen=True, kw_only=True)
class SyphonServerNotFound:
    name: str


type SyphonOpenResult = SyphonSource | SyphonServerNotFound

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
        return SyphonServerNotFound(name=server_name)
    return SyphonSource(client=_build_metal_client(matches[0]), pump=make_run_loop_pump())


@dataclass(frozen=True)
class CameraOpenFailed:
    index: int


type CameraOpenResult = CameraSource | CameraOpenFailed


def _capture_backend() -> int:
    if sys.platform == "darwin":
        # AVFoundation is the only camera backend macOS supports reliably.
        return cv2.CAP_AVFOUNDATION
    if sys.platform == "win32":
        # list_webcams() names devices via pygrabber's DirectShow enumeration order;
        # opening must use the same DSHOW backend for indices to line up with names.
        return cv2.CAP_DSHOW
    return cv2.CAP_ANY


def open_camera(index: int, fps_request: float | None = None) -> CameraOpenResult:
    backend = _capture_backend()
    capture = cv2.VideoCapture(index, backend)
    if not capture.isOpened():
        capture.release()
        return CameraOpenFailed(index=index)
    if fps_request is not None:
        # Best-effort: if the camera doesn't support the requested fps, it
        # silently keeps its default rate.
        capture.set(cv2.CAP_PROP_FPS, fps_request)
    return CameraSource(capture=capture)


MAX_PROBE_INDEX = 10
AVFOUNDATION_BACKEND_NAME = "AVFOUNDATION"
DSHOW_BACKEND_NAME = "DSHOW"


@dataclass(frozen=True, kw_only=True)
class WebcamInfoNamed:
    """A webcam whose device name is known (macOS: read via AVFoundation, no camera opened)."""

    kind: Literal["named"] = "named"
    index: int
    backend: str
    name: str


@dataclass(frozen=True, kw_only=True)
class WebcamInfoProbed:
    """A webcam found by opening it with cv2.VideoCapture; no name is available this way."""

    kind: Literal["probed"] = "probed"
    index: int
    backend: str


type WebcamInfo = WebcamInfoNamed | WebcamInfoProbed


def _probe_index(index: int, backend: int) -> WebcamInfoProbed | None:
    capture = cv2.VideoCapture(index, backend)
    try:
        if not capture.isOpened():
            return None
        return WebcamInfoProbed(index=index, backend=capture.getBackendName())
    finally:
        capture.release()


def _list_webcams_by_probe(max_index: int) -> list[WebcamInfo]:
    backend = _capture_backend()
    previous_log_level = cv2.utils.logging.getLogLevel()
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
    try:
        found: list[WebcamInfo] = []
        for index in range(max_index):
            info = _probe_index(index, backend)
            if info is not None:
                found.append(info)
        return found
    finally:
        cv2.utils.logging.setLogLevel(previous_log_level)


@dataclass(frozen=True)
class AvfDeviceRecord:
    """One AVCaptureDevice, reduced to the fields ordering/naming needs."""

    unique_id: str
    name: str


def _avf_records_to_webcam_infos(records: list[AvfDeviceRecord]) -> list[WebcamInfoNamed]:
    """Pure: mirrors OpenCV's AVFoundation backend index assignment exactly —
    video devices concatenated with muxed devices, then sorted ascending by uniqueID.
    """
    ordered = sorted(records, key=lambda record: record.unique_id)
    return [
        WebcamInfoNamed(index=index, backend=AVFOUNDATION_BACKEND_NAME, name=record.name)
        for index, record in enumerate(ordered)
    ]


def _avf_device_records() -> list[AvfDeviceRecord]:
    """darwin-only adapter: reads real devices via pyobjc, no camera ever opened.

    pyobjc has no type stubs, so this function is the sole place where its
    untyped surface is touched; every value is converted to `str` (an NSString
    bridge conversion) immediately, on the way into the typed `AvfDeviceRecord`.
    """
    # pyobjc frameworks expose symbols dynamically; pyright cannot see them statically.
    from AVFoundation import (  # pyright: ignore[reportMissingTypeStubs, reportMissingImports]
        AVCaptureDevice,  # pyright: ignore[reportAttributeAccessIssue, reportUnknownVariableType]
        AVMediaTypeMuxed,  # pyright: ignore[reportAttributeAccessIssue, reportUnknownVariableType]
        AVMediaTypeVideo,  # pyright: ignore[reportAttributeAccessIssue, reportUnknownVariableType]
    )

    # noqa: E501 below - each line's pyright ignore must sit on the exact diagnostic
    # line, so the rule-name list cannot be wrapped to stay under ruff's line-length.
    video = list(AVCaptureDevice.devicesWithMediaType_(AVMediaTypeVideo))  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType, reportUnknownArgumentType]  # noqa: E501
    muxed = list(AVCaptureDevice.devicesWithMediaType_(AVMediaTypeMuxed))  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType, reportUnknownArgumentType]  # noqa: E501
    return [
        AvfDeviceRecord(
            unique_id=str(device.uniqueID()),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # noqa: E501
            name=str(device.localizedName()),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # noqa: E501
        )
        for device in video + muxed  # pyright: ignore[reportUnknownVariableType]
    ]


def _dshow_names_to_webcam_infos(names: list[str]) -> list[WebcamInfoNamed]:
    """Pure: DirectShow's own enumeration order IS the cv2 CAP_DSHOW index order,
    so names keep their given order — unlike AVFoundation, this is never sorted.
    """
    return [
        WebcamInfoNamed(index=index, backend=DSHOW_BACKEND_NAME, name=name)
        for index, name in enumerate(names)
    ]


def _dshow_device_names() -> list[str]:
    """win32-only adapter: reads real devices via pygrabber, no camera ever opened.

    pygrabber has no type stubs and is win32-only, so this function is the sole
    place where its untyped surface is touched; every value is converted to
    `str` immediately, on the way into the typed list.
    """
    # pygrabber wraps DirectShow's COM interfaces; pyright cannot see them statically,
    # and the package is absent on non-win32 platforms entirely.
    from pygrabber.dshow_graph import (  # pyright: ignore[reportMissingTypeStubs, reportMissingImports]
        FilterGraph,  # pyright: ignore[reportUnknownVariableType]
    )

    return [
        str(name)  # pyright: ignore[reportUnknownArgumentType]
        for name in FilterGraph().get_input_devices()  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    ]


def list_webcams(max_index: int = MAX_PROBE_INDEX) -> list[WebcamInfo]:
    if sys.platform == "darwin":
        return list(_avf_records_to_webcam_infos(_avf_device_records()))
    if sys.platform == "win32":
        return list(_dshow_names_to_webcam_infos(_dshow_device_names()))
    return _list_webcams_by_probe(max_index)


def format_webcam_line(info: WebcamInfo) -> str:
    match info:
        case WebcamInfoNamed(index=index, name=name):
            return f"[{index}] {name}"
        case WebcamInfoProbed(index=index, backend=backend):
            return f"[{index}] backend={backend}"
        case _ as unreachable:
            assert_never(unreachable)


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
    on the camera path. Callers that need RGBA (e.g. the Syphon-facing preview) convert
    themselves; the capture worker's hot path no longer pays for a conversion it discards.
    """
    match source:
        case CameraSource(capture=capture):
            ok, frame = capture.read()
            if ok:
                return FrameReadyBgr(frame=frame)
            # A camera whose read failed but is still reported open is a transient
            # glitch; once it reports closed, the stream is genuinely finished.
            if not capture.isOpened():
                return EndOfStream()
            return ReadFailed()
        case SyntheticSource(width=width, height=height):
            # Camera reads block at the sensor rate; synthetic frames pace themselves.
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
        case CameraSource(capture=capture):
            capture.release()
        case SyntheticSource():
            pass
        case SyphonSource(client=client):
            client.stop()
        case _ as unreachable:
            assert_never(unreachable)
