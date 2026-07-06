"""PoC 2: real-time SCRFD face detection (insightface) drawn onto frames and published to Syphon."""

import math
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import cv2
import numpy as np
import numpy.typing as npt
import typer
from cv2.typing import MatLike
from poc1_camera_to_syphon import (
    FPS_REPORT_INTERVAL_S,
    FpsMeter,
    MetalTexture,
    bgr_to_rgba,
    ensure_texture,
    make_run_loop_pump,
    open_camera,
)
from syphon import SyphonMetalServer
from syphon.utils.numpy import copy_image_to_mtl_texture

if TYPE_CHECKING:
    from insightface.app import FaceAnalysis

type Box = tuple[int, int, int, int]
type Point = tuple[int, int]

MODEL_PACK_NAME = "buffalo_l"
# CoreML first; onnxruntime keeps CPU as the fallback for nodes CoreML rejects.
PREFERRED_PROVIDERS = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
BOX_COLOR_BGR = (0, 255, 0)
LANDMARK_COLOR_BGR = (0, 0, 255)
MAX_CONSECUTIVE_READ_FAILURES = 30

app = typer.Typer(add_completion=False)


@dataclass(frozen=True)
class DetectedFace:
    box: Box
    score: float
    landmarks: tuple[Point, ...]


@dataclass(frozen=True)
class LatencySummary:
    count: int
    p50_ms: float
    p95_ms: float


def _nearest_rank(sorted_samples: list[float], percentile: float) -> float:
    # Nearest-rank definition: the smallest sample with at least `percentile`% at or below it.
    rank = math.ceil(percentile / 100.0 * len(sorted_samples))
    return sorted_samples[max(rank, 1) - 1]


LABEL_MARGIN_PX = 6
LABEL_LINE_HEIGHT_PX = 16


def label_origin(box: Box) -> Point:
    """Bottom-left text origin: above the box, or inside it when the box touches the top."""
    x1, y1, _, _ = box
    if y1 >= LABEL_LINE_HEIGHT_PX:
        return (x1, y1 - LABEL_MARGIN_PX)
    return (x1, y1 + LABEL_LINE_HEIGHT_PX)


def annotated_image_path(source: Path) -> Path:
    return source.with_name(f"{source.stem}_annotated{source.suffix}")


def summarize_latencies(samples_ms: Sequence[float]) -> LatencySummary | None:
    if len(samples_ms) == 0:
        return None
    ordered = sorted(samples_ms)
    return LatencySummary(
        count=len(ordered),
        p50_ms=_nearest_rank(ordered, 50.0),
        p95_ms=_nearest_rank(ordered, 95.0),
    )


def _clamp(value: int, upper: int) -> int:
    return min(max(value, 0), upper)


def clamp_box(box: Box, frame_width: int, frame_height: int) -> Box:
    x1, y1, x2, y2 = box
    return (
        _clamp(x1, frame_width - 1),
        _clamp(y1, frame_height - 1),
        _clamp(x2, frame_width - 1),
        _clamp(y2, frame_height - 1),
    )


def clamp_point(point: Point, frame_width: int, frame_height: int) -> Point:
    x, y = point
    return (_clamp(x, frame_width - 1), _clamp(y, frame_height - 1))


def face_from_detection(
    bbox: npt.NDArray[np.floating],
    score: float | np.floating,
    kps: npt.NDArray[np.floating] | None,
    frame_width: int,
    frame_height: int,
) -> DetectedFace:
    # round(): detector coordinates are sub-pixel; nearest pixel keeps boxes centred.
    x1, y1, x2, y2 = (round(float(v)) for v in bbox[:4])
    box = clamp_box((x1, y1, x2, y2), frame_width, frame_height)
    landmarks: tuple[Point, ...] = ()
    if kps is not None:
        landmarks = tuple(
            clamp_point((round(float(x)), round(float(y))), frame_width, frame_height)
            for x, y in kps
        )
    return DetectedFace(box=box, score=float(score), landmarks=landmarks)


@dataclass(frozen=True)
class Detector:
    analysis: "FaceAnalysis"
    active_providers: tuple[str, ...]


def _build_detector(det_size: int, providers: Sequence[str]) -> Detector:
    # Imported lazily: FaceAnalysis() downloads the model pack on first use, and the
    # pure helpers above must stay importable without it.
    from insightface.app import FaceAnalysis

    analysis = FaceAnalysis(
        name=MODEL_PACK_NAME,
        allowed_modules=["detection"],
        providers=list(providers),
    )
    analysis.prepare(ctx_id=0, det_size=(det_size, det_size))
    session = analysis.models["detection"].session
    active_providers: tuple[str, ...] = tuple(session.get_providers())
    return Detector(analysis=analysis, active_providers=active_providers)


def _warmup_succeeds(detector: Detector, det_size: int) -> bool:
    """Run one inference on a blank frame; CoreML EP shape bugs only surface at run time."""
    # ORT's pybind exceptions (Fail, InvalidArgument, ...) subclass Exception directly.
    from onnxruntime.capi.onnxruntime_pybind11_state import Fail as OrtFail

    warmup_frame = np.zeros((det_size, det_size, 3), dtype=np.uint8)
    try:
        detect_faces(detector, warmup_frame)
    except OrtFail:
        return False
    return True


def create_detector(det_size: int) -> Detector:
    detector = _build_detector(det_size, PREFERRED_PROVIDERS)
    if _warmup_succeeds(detector, det_size):
        return detector
    # CoreML EP freezes SCRFD's dynamic H/W at 640, so other det sizes crash mid-inference.
    print(
        "warning: CoreML execution failed at this det-size, falling back to CPU",
        file=sys.stderr,
    )
    return _build_detector(det_size, ["CPUExecutionProvider"])


def detect_faces(detector: Detector, frame_bgr: MatLike) -> list[DetectedFace]:
    height, width = frame_bgr.shape[0], frame_bgr.shape[1]
    faces: list[DetectedFace] = []
    for raw in detector.analysis.get(frame_bgr):
        raw_kps = raw.kps
        faces.append(
            face_from_detection(
                np.asarray(raw.bbox, dtype=np.float64),
                float(raw.det_score),
                None if raw_kps is None else np.asarray(raw_kps, dtype=np.float64),
                frame_width=width,
                frame_height=height,
            )
        )
    return faces


def draw_faces(frame_bgr: MatLike, faces: Sequence[DetectedFace]) -> None:
    for face in faces:
        x1, y1, x2, y2 = face.box
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), BOX_COLOR_BGR, 2)
        cv2.putText(
            frame_bgr,
            f"{face.score:.2f}",
            label_origin(face.box),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            BOX_COLOR_BGR,
            1,
            cv2.LINE_AA,
        )
        for point in face.landmarks:
            cv2.circle(frame_bgr, point, 2, LANDMARK_COLOR_BGR, -1)


def print_provider_report(detector: Detector) -> None:
    print(f"ort session providers: {', '.join(detector.active_providers)}")


@app.command()
def image(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Image to detect on.")],
    det_size: Annotated[int, typer.Option(help="Square detector input size.")] = 640,
    min_faces: Annotated[int, typer.Option(help="Exit non-zero below this face count.")] = 0,
) -> None:
    """Detect faces on a single image and save an annotated copy next to it."""
    frame = cv2.imread(str(path))
    if frame is None:
        print(f"error: could not decode image {path}", file=sys.stderr)
        raise typer.Exit(code=1)

    detector = create_detector(det_size)
    print_provider_report(detector)
    faces = detect_faces(detector, frame)

    print(f"faces: {len(faces)}")
    for index, face in enumerate(faces):
        print(f"  [{index}] box={face.box} score={face.score:.4f}")

    draw_faces(frame, faces)
    output_path = annotated_image_path(path)
    if not cv2.imwrite(str(output_path), frame):
        print(f"error: could not write {output_path}", file=sys.stderr)
        raise typer.Exit(code=1)
    print(f"annotated copy: {output_path}")

    if len(faces) < min_faces:
        print(f"error: expected at least {min_faces} face(s)", file=sys.stderr)
        raise typer.Exit(code=1)


@dataclass(frozen=True)
class LiveRunReport:
    published_frames: int
    end_to_end_fps: float
    capture_ms: LatencySummary | None
    detection_ms: LatencySummary | None


def _print_latency(label: str, summary: LatencySummary | None) -> None:
    if summary is None:
        print(f"{label}: no samples")
        return
    print(f"{label}: p50 {summary.p50_ms:.1f} ms / p95 {summary.p95_ms:.1f} ms (n={summary.count})")


def live_loop(
    capture: cv2.VideoCapture,
    detector: Detector,
    server: SyphonMetalServer,
    duration_s: float,
    flip: bool,
) -> LiveRunReport:
    run_loop_pump = make_run_loop_pump()
    meter = FpsMeter(FPS_REPORT_INTERVAL_S)
    capture_ms: list[float] = []
    detection_ms: list[float] = []
    texture: MetalTexture | None = None
    consecutive_failures = 0
    deadline = time.monotonic() + duration_s

    while time.monotonic() < deadline:
        read_started = time.perf_counter()
        ok, frame = capture.read()
        if not ok:
            consecutive_failures += 1
            if consecutive_failures >= MAX_CONSECUTIVE_READ_FAILURES:
                print(
                    f"error: {consecutive_failures} consecutive frame reads failed, giving up",
                    file=sys.stderr,
                )
                break
            continue
        consecutive_failures = 0
        detect_started = time.perf_counter()
        capture_ms.append((detect_started - read_started) * 1000.0)

        faces = detect_faces(detector, frame)
        detection_ms.append((time.perf_counter() - detect_started) * 1000.0)

        draw_faces(frame, faces)
        rgba = bgr_to_rgba(frame)
        height, width = rgba.shape[0], rgba.shape[1]
        texture = ensure_texture(texture, server.device, width, height)
        copy_image_to_mtl_texture(rgba, texture)
        server.publish_frame_texture(texture, is_flipped=flip)
        run_loop_pump.update_run_loop()

        interval_fps = meter.tick(time.monotonic())
        if interval_fps is not None:
            print(f"fps: {interval_fps:.1f} (faces: {len(faces)})")

    summary = meter.summary()
    return LiveRunReport(
        published_frames=summary.total_frames,
        end_to_end_fps=summary.mean_fps,
        capture_ms=summarize_latencies(capture_ms),
        detection_ms=summarize_latencies(detection_ms),
    )


@app.command()
def live(
    camera: Annotated[int, typer.Option(help="Camera device index (AVFoundation).")] = 0,
    duration: Annotated[float, typer.Option(help="Seconds to run.")] = 10.0,
    det_size: Annotated[int, typer.Option(help="Square detector input size.")] = 640,
    server_name: Annotated[str, typer.Option(help="Syphon server name.")] = "web-cam-mask-poc2",
    flip: Annotated[
        bool, typer.Option("--flip/--no-flip", help="Publish frames as vertically flipped.")
    ] = True,
) -> None:
    """Detect faces on live camera frames and publish annotated frames to Syphon."""
    detector = create_detector(det_size)
    print_provider_report(detector)

    capture = open_camera(camera)
    if capture is None:
        print(f"error: could not open camera {camera} via AVFoundation", file=sys.stderr)
        raise typer.Exit(code=1)

    server = SyphonMetalServer(server_name)
    try:
        print(f"publishing to Syphon server '{server_name}' for {duration:.0f}s")
        report = live_loop(capture, detector, server, duration, flip)
    except KeyboardInterrupt:
        raise typer.Exit(code=130) from None
    finally:
        server.stop()
        capture.release()

    if report.published_frames == 0:
        print("error: no frames were published", file=sys.stderr)
        raise typer.Exit(code=1)
    print(f"published {report.published_frames} frames, end-to-end fps {report.end_to_end_fps:.1f}")
    _print_latency("capture", report.capture_ms)
    _print_latency("detection", report.detection_ms)


if __name__ == "__main__":
    app()
