"""PoC: 自前の SyphonSink でテスト映像を送信しつつ、SyphonMetalClient で受信して実測する。

検証:
- (a) client.has_new_frame を新フレームとして検出するのに run-loop pump が要るか
- (b) 受信 FPS
- (c) copy_mtl_texture_to_image の RGBA が送信内容と一致するか(RGBA→BGR 整合)
- (d) 送信を止めた(サーバー retire)後に client.is_valid が False になるか
実行は時間制限付き(既定 8 秒)。
"""

from __future__ import annotations

import threading
import time

import numpy as np

from ravioli.core.frames import RgbaFrame
from ravioli.core.sink import SyphonSink, create_sink

SERVER_NAME = "ravioli-poc-src"
DURATION_S = 8.0


def _solid_rgba(width: int, height: int, rgb: tuple[int, int, int]) -> RgbaFrame:
    frame = np.zeros((height, width, 4), dtype=np.uint8)
    frame[:, :, 0] = rgb[0]
    frame[:, :, 1] = rgb[1]
    frame[:, :, 2] = rgb[2]
    frame[:, :, 3] = 255
    return frame


def _run_sender(stop: threading.Event) -> None:
    result = create_sink(SERVER_NAME, platform="darwin")
    assert isinstance(result, SyphonSink)
    try:
        i = 0
        while not stop.is_set():
            frame = _solid_rgba(320, 240, (255, 0, 0) if i % 2 == 0 else (0, 255, 0))
            result.publish(frame)
            i += 1
            time.sleep(1.0 / 30.0)
    finally:
        result.close()


def main() -> None:
    from syphon import (  # pyright: ignore[reportMissingTypeStubs]
        SyphonMetalClient,
        SyphonServerDescription,
        SyphonServerDirectory,
    )
    from syphon.utils.numpy import (
        copy_mtl_texture_to_image,  # pyright: ignore[reportMissingTypeStubs]
    )

    stop = threading.Event()
    sender = threading.Thread(target=_run_sender, args=(stop,), daemon=True)
    sender.start()
    time.sleep(1.0)  # let the server announce

    directory = SyphonServerDirectory()
    directory.run_loop_interval = 0.05
    directory.update_run_loop()
    # syphon-python 0.1.1's `.servers` raises KeyError for servers announced without
    # an icon (see poc1_verify_client.py) — SyphonMetalServer publishes without one,
    # so fall back to the raw ObjC directory and build SyphonServerDescription by hand,
    # tolerating a missing icon key.
    try:
        servers = [d for d in directory.servers if d.name == SERVER_NAME]
    except KeyError:
        print(
            "directory.servers raised KeyError (syphon-python 0.1.1 no-icon bug) "
            "-> using raw directory"
        )
        raw_directory = directory._syphonServerDirectoryObjC.sharedDirectory()  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType]
        servers = [
            SyphonServerDescription(
                uuid=str(raw["SyphonServerDescriptionUUIDKey"]),  # pyright: ignore[reportUnknownArgumentType]
                name=str(raw["SyphonServerDescriptionNameKey"]),  # pyright: ignore[reportUnknownArgumentType]
                app_name=str(raw["SyphonServerDescriptionAppNameKey"]),  # pyright: ignore[reportUnknownArgumentType]
                icon=raw.get("SyphonServerDescriptionIconKey"),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
                raw=raw,
            )
            for raw in raw_directory.servers()  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
            if str(raw["SyphonServerDescriptionNameKey"]) == SERVER_NAME  # pyright: ignore[reportUnknownArgumentType]
        ]
    print(f"discovered servers matching {SERVER_NAME!r}: {len(servers)}")
    assert len(servers) >= 1, "sender server was not discovered"

    client = SyphonMetalClient(servers[0])
    pump = SyphonServerDirectory()
    pump.run_loop_interval = 0.001

    import Metal  # pyright: ignore[reportMissingTypeStubs, reportMissingImports]

    rgba8unorm: int = Metal.MTLPixelFormatRGBA8Unorm  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue]
    bgra8unorm: int = Metal.MTLPixelFormatBGRA8Unorm  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue]
    print(f"MTLPixelFormatRGBA8Unorm={rgba8unorm} MTLPixelFormatBGRA8Unorm={bgra8unorm}")

    started = time.monotonic()
    received = 0
    last_colors: list[tuple[int, ...]] = []
    last_colors_as_bgra: list[tuple[int, ...]] = []
    unpumped_new_frame_polls = 0
    while time.monotonic() - started < DURATION_S:
        pump.update_run_loop()
        if not client.is_valid:
            print("client became invalid (server retired)")
            break
        if not client.has_new_frame:
            continue
        texture = client.new_frame_image
        rgba = copy_mtl_texture_to_image(texture)
        received += 1
        if received <= 4:
            px = tuple(int(c) for c in rgba[0, 0, :3])
            last_colors.append(px)
            # hypothesis: bytes are laid out B,G,R,A (BGRA8Unorm), so index [2,1,0] is the
            # true R,G,B order.
            px_bgra_corrected = tuple(int(c) for c in rgba[0, 0, [2, 1, 0]])
            last_colors_as_bgra.append(px_bgra_corrected)
            if received == 1:
                print(f"received texture.pixelFormat()={texture.pixelFormat()!r}")
    elapsed = max(time.monotonic() - started, 1e-6)
    print(f"received={received} fps={received / elapsed:.1f} first_colors={last_colors}")
    print(f"first_colors_if_bgra_swapped(index [2,1,0] as RGB)={last_colors_as_bgra}")

    # (a) run-loop pump が本当に必須か: 一度取得済みの client に対して、pump を完全に
    # 止めた状態で has_new_frame -> new_frame_image を実際に消費し、新フレームが
    # 継続的に届き続けるか(=フラグが使い回しでなく本当に更新されているか)を確認する。
    unpumped_window_s = 2.0
    unpumped_started = time.monotonic()
    unpumped_received = 0
    while time.monotonic() - unpumped_started < unpumped_window_s:
        if client.is_valid and client.has_new_frame:
            _ = copy_mtl_texture_to_image(client.new_frame_image)
            unpumped_received += 1
            unpumped_new_frame_polls += 1
        time.sleep(0.005)
    unpumped_fps = unpumped_received / unpumped_window_s
    print(
        f"WITHOUT pump over {unpumped_window_s:.1f}s: consumed_frames={unpumped_received} "
        f"fps={unpumped_fps:.1f}"
    )

    # retire 検証: 送信を止めて is_valid の遷移を観察
    stop.set()
    sender.join(timeout=2.0)
    retire_started = time.monotonic()
    went_invalid = False
    for _ in range(500):
        pump.update_run_loop()
        if not client.is_valid:
            went_invalid = True
            break
        time.sleep(0.01)
    retire_elapsed = time.monotonic() - retire_started
    if went_invalid:
        print(f"is_valid went False after sender stop, elapsed={retire_elapsed:.3f}s")
    else:
        print(f"is_valid did NOT go False within {retire_elapsed:.3f}s of sender stop")
    client.stop()


if __name__ == "__main__":
    main()
