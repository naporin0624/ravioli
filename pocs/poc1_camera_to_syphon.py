"""PoC 1: webcam capture published to Syphon as RGBA Metal textures (no ML)."""

import sys
import time
from dataclasses import dataclass
from typing import Annotated, Protocol, assert_never

import cv2
import numpy as np
import numpy.typing as npt
import typer
from cv2.typing import MatLike
from syphon import SyphonMetalServer, SyphonServerDirectory
from syphon.utils.numpy import copy_image_to_mtl_texture
from syphon.utils.raw import create_mtl_texture

SYNTHETIC_WIDTH = 1280
SYNTHETIC_HEIGHT = 720
SYNTHETIC_FRAME_INTERVAL_S = 1.0 / 60.0
RUN_LOOP_PUMP_INTERVAL_S = 0.001
FPS_REPORT_INTERVAL_S = 2.0
MAX_CONSECUTIVE_READ_FAILURES = 30

app = typer.Typer(add_completion=False)


class MetalTexture(Protocol):
    """The slice of the PyObjC MTLTexture surface this script relies on."""

    def width(self) -> int: ...

    def height(self) -> int: ...


@dataclass(frozen=True)
class CameraSource:
    capture: cv2.VideoCapture


@dataclass(frozen=True)
class SyntheticSource:
    width: int
    height: int


type FrameSource = CameraSource | SyntheticSource


@dataclass(frozen=True)
class FpsSummary:
    total_frames: int
    mean_fps: float


class FpsMeter:
    """Tracks frame timestamps; reports interval FPS and an overall summary."""

    def __init__(self, report_interval_s: float) -> None:
        self._report_interval_s = report_interval_s
        self._first_tick_at: float | None = None
        self._last_tick_at: float | None = None
        self._last_report_at: float | None = None
        self._frames_since_report = 0
        self._total_frames = 0

    def tick(self, now: float) -> float | None:
        """Record one frame; return the interval FPS when a report is due."""
        self._total_frames += 1
        self._last_tick_at = now
        if self._first_tick_at is None or self._last_report_at is None:
            # The first frame is the timing baseline, not a measured interval.
            self._first_tick_at = now
            self._last_report_at = now
            return None
        self._frames_since_report += 1
        elapsed = now - self._last_report_at
        if elapsed < self._report_interval_s or elapsed <= 0.0:
            return None
        interval_fps = self._frames_since_report / elapsed
        self._frames_since_report = 0
        self._last_report_at = now
        return interval_fps

    def summary(self) -> FpsSummary:
        if self._first_tick_at is None or self._last_tick_at is None:
            return FpsSummary(total_frames=0, mean_fps=0.0)
        elapsed = self._last_tick_at - self._first_tick_at
        if elapsed <= 0.0:
            return FpsSummary(total_frames=self._total_frames, mean_fps=0.0)
        # The first frame opens the window, so N frames span N-1 intervals.
        mean_fps = (self._total_frames - 1) / elapsed
        return FpsSummary(total_frames=self._total_frames, mean_fps=mean_fps)


def bgr_to_rgba(frame: MatLike) -> npt.NDArray[np.uint8]:
    rgba = cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA)
    return np.ascontiguousarray(rgba, dtype=np.uint8)


def synthetic_rgba_frame(width: int, height: int, phase: int) -> npt.NDArray[np.uint8]:
    """Moving-gradient RGBA test frame; `phase` shifts the pattern each frame."""
    columns = ((np.arange(width, dtype=np.int64) + phase) % 256).astype(np.uint8)
    height_span = height - 1 if height > 1 else 1
    rows = (np.arange(height, dtype=np.int64) * 255 // height_span).astype(np.uint8)
    frame = np.empty((height, width, 4), dtype=np.uint8)
    frame[:, :, 0] = columns[np.newaxis, :]
    frame[:, :, 1] = rows[:, np.newaxis]
    frame[:, :, 2] = phase % 256
    frame[:, :, 3] = 255
    return frame


def open_camera(index: int) -> cv2.VideoCapture | None:
    capture = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    if not capture.isOpened():
        capture.release()
        return None
    return capture


def read_rgba_frame(source: FrameSource, frame_index: int) -> npt.NDArray[np.uint8] | None:
    match source:
        case CameraSource(capture=capture):
            ok, frame = capture.read()
            if not ok:
                return None
            return bgr_to_rgba(frame)
        case SyntheticSource(width=width, height=height):
            # Camera reads block at the sensor rate; synthetic frames pace themselves.
            time.sleep(SYNTHETIC_FRAME_INTERVAL_S)
            return synthetic_rgba_frame(width, height, frame_index)
        case _ as unreachable:
            assert_never(unreachable)


def release_source(source: FrameSource) -> None:
    match source:
        case CameraSource(capture=capture):
            capture.release()
        case SyntheticSource():
            pass
        case _ as unreachable:
            assert_never(unreachable)


def ensure_texture(
    texture: MetalTexture | None, device: object, width: int, height: int
) -> MetalTexture:
    if texture is not None and texture.width() == width and texture.height() == height:
        return texture
    created: MetalTexture = create_mtl_texture(device, width, height)
    return created


def make_run_loop_pump() -> SyphonServerDirectory:
    """Build a helper whose update_run_loop() briefly processes pending Cocoa events.

    Syphon discovery uses distributed notifications: without run-loop iterations the
    server never answers directory announce requests and stays invisible to clients.
    """
    pump = SyphonServerDirectory()
    pump.run_loop_interval = RUN_LOOP_PUMP_INTERVAL_S
    return pump


def publish_loop(
    source: FrameSource,
    server: SyphonMetalServer,
    meter: FpsMeter,
    duration_s: float,
    flip: bool,
) -> None:
    texture: MetalTexture | None = None
    run_loop_pump = make_run_loop_pump()
    deadline = None if duration_s <= 0.0 else time.monotonic() + duration_s
    frame_index = 0
    consecutive_failures = 0
    while deadline is None or time.monotonic() < deadline:
        frame = read_rgba_frame(source, frame_index)
        if frame is None:
            consecutive_failures += 1
            if consecutive_failures >= MAX_CONSECUTIVE_READ_FAILURES:
                print(
                    f"error: {consecutive_failures} consecutive frame reads failed, giving up",
                    file=sys.stderr,
                )
                return
            continue
        consecutive_failures = 0
        height, width = frame.shape[0], frame.shape[1]
        texture = ensure_texture(texture, server.device, width, height)
        copy_image_to_mtl_texture(frame, texture)
        server.publish_frame_texture(texture, is_flipped=flip)
        run_loop_pump.update_run_loop()
        frame_index += 1
        interval_fps = meter.tick(time.monotonic())
        if interval_fps is not None:
            print(f"fps: {interval_fps:.1f}")


def open_source(synthetic: bool, camera: int) -> FrameSource | None:
    if synthetic:
        return SyntheticSource(width=SYNTHETIC_WIDTH, height=SYNTHETIC_HEIGHT)
    capture = open_camera(camera)
    if capture is None:
        return None
    return CameraSource(capture=capture)


@app.command()
def main(
    camera: Annotated[int, typer.Option(help="Camera device index (AVFoundation).")] = 0,
    duration: Annotated[float, typer.Option(help="Seconds to run; 0 runs until Ctrl-C.")] = 0.0,
    server_name: Annotated[str, typer.Option(help="Syphon server name.")] = "web-cam-mask",
    flip: Annotated[
        bool, typer.Option("--flip/--no-flip", help="Publish frames as vertically flipped.")
    ] = True,
    synthetic: Annotated[
        bool, typer.Option(help="Publish a generated moving gradient instead of camera input.")
    ] = False,
) -> None:
    source = open_source(synthetic, camera)
    if source is None:
        print(f"error: could not open camera {camera} via AVFoundation", file=sys.stderr)
        raise typer.Exit(code=1)

    server = SyphonMetalServer(server_name)
    meter = FpsMeter(FPS_REPORT_INTERVAL_S)
    try:
        print(f"publishing to Syphon server '{server_name}' (Ctrl-C to stop)")
        publish_loop(source, server, meter, duration, flip)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
        release_source(source)

    result = meter.summary()
    if result.total_frames == 0:
        print("error: no frames were published", file=sys.stderr)
        raise typer.Exit(code=1)
    print(f"published {result.total_frames} frames, mean fps {result.mean_fps:.1f}")


if __name__ == "__main__":
    app()
