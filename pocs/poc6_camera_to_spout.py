"""PoC 6: webcam capture published to Spout via SpoutGL sendImage (no ML).

検証項目:
  1. createOpenGL() + sendImage ループが動き、sendImage が False を返し続けない。
  2. OBS + Spout2 plugin の Spout source で映像が正立表示される（invert 値の確定）。
  3. 解像度が変わっても送信が継続する。
実行: uv run python pocs/poc6_camera_to_spout.py --camera-index 0 --invert/--no-invert
Ctrl+C で終了。OBS 側は Spout2 Capture source を追加し、Sender を "poc6-spout" に。
"""

import sys
import time
from typing import Annotated

import cv2
import numpy as np
import SpoutGL  # pyright: ignore[reportMissingTypeStubs]
import typer

SENDER_NAME = "poc6-spout"
FPS_REPORT_INTERVAL_S = 2.0

app = typer.Typer(add_completion=False)


@app.command()
def main(
    camera_index: Annotated[int, typer.Option(help="cv2 camera index")] = 0,
    invert: Annotated[bool, typer.Option(help="sendImage bInvert flag")] = False,
) -> int:
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        typer.echo(f"failed to open camera {camera_index}", err=True)
        return 1
    sender = SpoutGL.SpoutSender()  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType, reportAttributeAccessIssue]
    created = sender.createOpenGL()  # pyright: ignore[reportUnknownMemberType]
    typer.echo(f"createOpenGL -> {created}")
    sender.setSenderName(SENDER_NAME)  # pyright: ignore[reportUnknownMemberType]
    frames = 0
    ok_sends = 0
    last_report = time.monotonic()
    try:
        while True:
            read_ok, frame_bgr = capture.read()
            if not read_ok:
                continue
            rgba = np.ascontiguousarray(
                cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGBA), dtype=np.uint8
            )
            height, width = rgba.shape[0], rgba.shape[1]
            sent = sender.sendImage(  # pyright: ignore[reportUnknownMemberType]
                rgba,
                width,
                height,
                SpoutGL.enums.GL_RGBA,  # pyright: ignore[reportAttributeAccessIssue]
                invert,
                0,
            )
            frames += 1
            if sent:
                ok_sends += 1
            now = time.monotonic()
            if now - last_report >= FPS_REPORT_INTERVAL_S:
                typer.echo(
                    f"frames={frames} ok_sends={ok_sends} "
                    f"size={width}x{height} invert={invert}"
                )
                last_report = now
    except KeyboardInterrupt:
        typer.echo("interrupted")
    finally:
        sender.releaseSender()  # pyright: ignore[reportUnknownMemberType]
        sender.closeOpenGL()  # pyright: ignore[reportUnknownMemberType]
        capture.release()
    return 0


if __name__ == "__main__":
    sys.exit(app())
