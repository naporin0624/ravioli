"""PoC 4: wired-track face masking — fx-demo's trace effect, applied only to face regions.

Three visual variants (see README/CLAUDE.md for the full spec):
  a) trace-faithful  — censor fill + head-ellipse contour + echo trail + HUD.
  b) wired-plexus    — censor fill + Canny inner contours + plexus wires + echo trail.
  c) echo-silhouette — pixelated + graded fill + head-ellipse echo trail + HUD.

All variants fully occlude the face; the fill layer is never optional.
"""

import math
import sys
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Annotated, assert_never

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
from poc2_face_detection import (
    LABEL_LINE_HEIGHT_PX,
    LABEL_MARGIN_PX,
    Box,
    DetectedFace,
    Detector,
    LatencySummary,
    Point,
    clamp_box,
    create_detector,
    detect_faces,
    label_origin,
    print_provider_report,
    summarize_latencies,
)
from syphon import SyphonMetalServer
from syphon.utils.numpy import copy_image_to_mtl_texture

type ColorBGR = tuple[int, int, int]

app = typer.Typer(add_completion=False)

# --------------------------------------------------------------------------
# Palette (hex values from the fx-demo trace spec, converted to OpenCV's BGR)
# --------------------------------------------------------------------------
COLOR_CONTOUR_BGR: ColorBGR = (242, 242, 242)  # #f2f2f2
COLOR_WIRE_BGR: ColorBGR = (191, 191, 191)  # #bfbfbf
COLOR_HUD_BOX_BGR: ColorBGR = (255, 52, 26)  # #1a34ff
COLOR_HUD_MARKER_BGR: ColorBGR = (59, 66, 179)  # #b3423b
COLOR_LABEL_BG_BGR: ColorBGR = (28, 19, 14)  # #0e131c
COLOR_LABEL_TEXT_BGR: ColorBGR = (255, 255, 255)
COLOR_FILL_BGR: ColorBGR = (10, 10, 10)  # #0a0a0a — opaque censor fill

# --------------------------------------------------------------------------
# Echo trail: every-Nth-frame contour snapshots in a bounded ring buffer.
# --------------------------------------------------------------------------
ECHO_MAX_LEN = 10
ECHO_SNAPSHOT_INTERVAL_FRAMES = 3
ECHO_MAX_ALPHA = 110.0 / 255.0


def should_snapshot_frame(
    frame_index: int, interval_frames: int = ECHO_SNAPSHOT_INTERVAL_FRAMES
) -> bool:
    return frame_index % interval_frames == 0


def echo_alpha(index: int, count: int) -> float:
    """Draw weight for the `index`-th oldest of `count` echoes: older is fainter."""
    return ((index + 1) / (count + 1)) * ECHO_MAX_ALPHA


class EchoTrail:
    """Bounded history of contour snapshots for one tracked face."""

    def __init__(self, maxlen: int = ECHO_MAX_LEN) -> None:
        self._buffer: deque[tuple[Point, ...]] = deque(maxlen=maxlen)

    def push(self, contour: tuple[Point, ...]) -> None:
        self._buffer.append(contour)

    def echoes(self) -> list[tuple[tuple[Point, ...], float]]:
        """Oldest-first (contour, alpha) pairs; alpha increases toward the newest."""
        count = len(self._buffer)
        return [(contour, echo_alpha(i, count)) for i, contour in enumerate(self._buffer)]

    def __len__(self) -> int:
        return len(self._buffer)


# --------------------------------------------------------------------------
# Face-to-track matching (greedy nearest-centroid; no detector-provided IDs).
# --------------------------------------------------------------------------
def box_centroid(box: Box) -> Point:
    x1, y1, x2, y2 = box
    return ((x1 + x2) // 2, (y1 + y2) // 2)


def euclidean_distance(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def match_faces_to_tracks(
    face_centroids: Sequence[Point],
    track_ids: Sequence[int],
    track_centroids: Sequence[Point],
    max_distance_px: float,
) -> list[int | None]:
    """Assign each face the nearest unclaimed track within range; None starts a new track."""
    candidates: list[tuple[float, int, int]] = []
    for face_index, face_centroid in enumerate(face_centroids):
        for track_index, track_centroid in enumerate(track_centroids):
            distance = euclidean_distance(face_centroid, track_centroid)
            if distance <= max_distance_px:
                candidates.append((distance, face_index, track_index))
    candidates.sort(key=lambda candidate: candidate[0])

    assigned: list[int | None] = [None] * len(face_centroids)
    claimed_faces: set[int] = set()
    claimed_tracks: set[int] = set()
    for _distance, face_index, track_index in candidates:
        if face_index in claimed_faces or track_index in claimed_tracks:
            continue
        assigned[face_index] = track_ids[track_index]
        claimed_faces.add(face_index)
        claimed_tracks.add(track_index)
    return assigned


# --------------------------------------------------------------------------
# Plexus wires: lines between anchor points within a normalized max distance.
# --------------------------------------------------------------------------
WIRE_MAX_DISTANCE_NORM = 0.5
WIRE_MIN_ALPHA = 90.0 / 255.0
WIRE_MAX_ALPHA = 220.0 / 255.0
WIRE_MAX_COUNT = 32


def normalized_distance(a: Point, b: Point, box: Box) -> float:
    """Euclidean distance divided by the box diagonal; 0.0 for a degenerate (zero-size) box."""
    x1, y1, x2, y2 = box
    diagonal = math.hypot(x2 - x1, y2 - y1)
    if diagonal <= 0.0:
        return 0.0
    return euclidean_distance(a, b) / diagonal


def wire_strength(
    distance_norm: float, max_distance_norm: float = WIRE_MAX_DISTANCE_NORM
) -> float | None:
    """None when the pair is at or beyond wiring range."""
    if distance_norm >= max_distance_norm:
        return None
    return 1.0 - distance_norm / max_distance_norm


def wire_alpha(strength: float) -> float:
    return WIRE_MIN_ALPHA + strength * (WIRE_MAX_ALPHA - WIRE_MIN_ALPHA)


@dataclass(frozen=True)
class WireSegment:
    a: Point
    b: Point
    strength: float


def select_wire_segments(
    points: Sequence[Point],
    box: Box,
    max_distance_norm: float = WIRE_MAX_DISTANCE_NORM,
    max_wires: int = WIRE_MAX_COUNT,
) -> list[WireSegment]:
    """Every in-range pair, strongest first, capped at `max_wires`."""
    segments: list[WireSegment] = []
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            distance_norm = normalized_distance(points[i], points[j], box)
            strength = wire_strength(distance_norm, max_distance_norm)
            if strength is None:
                continue
            segments.append(WireSegment(a=points[i], b=points[j], strength=strength))
    segments.sort(key=lambda segment: segment.strength, reverse=True)
    return segments[:max_wires]


# --------------------------------------------------------------------------
# Contour simplification epsilon, scaled to the face box (replaces fx-demo's
# fixed-resolution RDP epsilon, which assumed a full-frame marching-squares
# contour rather than a small face crop).
# --------------------------------------------------------------------------
RDP_EPSILON_NORM = 0.006


def rdp_epsilon_px(box: Box, epsilon_norm: float = RDP_EPSILON_NORM) -> float:
    x1, y1, x2, y2 = box
    diagonal = math.hypot(x2 - x1, y2 - y1)
    return epsilon_norm * diagonal


def expand_box(box: Box, margin_ratio: float) -> Box:
    x1, y1, x2, y2 = box
    width = x2 - x1
    height = y2 - y1
    margin_x = round(width * margin_ratio)
    margin_y = round(height * margin_ratio)
    return (x1 - margin_x, y1 - margin_y, x2 + margin_x, y2 + margin_y)


# --------------------------------------------------------------------------
# Rounded-rect / head-ellipse geometry.
# --------------------------------------------------------------------------
def rounded_rect_corner_centers(box: Box, radius: int) -> tuple[Point, Point, Point, Point]:
    """Centers of the four corner arcs: top-left, top-right, bottom-right, bottom-left."""
    x1, y1, x2, y2 = box
    return (
        (x1 + radius, y1 + radius),
        (x2 - radius, y1 + radius),
        (x2 - radius, y2 - radius),
        (x1 + radius, y2 - radius),
    )


@dataclass(frozen=True)
class EllipseGeometry:
    center: Point
    axes: tuple[int, int]
    angle: float


def head_ellipse_geometry(box: Box, upward_extend_ratio: float) -> EllipseGeometry:
    """Ellipse covering the face box, extended upward to include hair/head shape."""
    x1, y1, x2, y2 = box
    width = x2 - x1
    height = y2 - y1
    extended_top = y1 - round(height * upward_extend_ratio)
    center_x = x1 + width // 2
    center_y = (y2 + extended_top) // 2
    axis_y = (y2 - extended_top) // 2
    return EllipseGeometry(center=(center_x, center_y), axes=(width // 2, axis_y), angle=0.0)


# --------------------------------------------------------------------------
# Pixelate block math (variant C identity destruction) and scanline grade.
# --------------------------------------------------------------------------
def pixelate_dims(width: int, height: int, block_px: int) -> tuple[int, int]:
    """Downscaled dims so each output cell covers roughly `block_px` source pixels."""
    return (max(1, round(width / block_px)), max(1, round(height / block_px)))


def scanline_factor(row_norm: float, base: float, amplitude: float) -> float:
    """Per-row brightness multiplier: `base + amplitude * sin(row_norm * pi)`."""
    return base + amplitude * math.sin(row_norm * math.pi)


def jittered_contour(contour: tuple[Point, ...], scale: float, offset: Point) -> tuple[Point, ...]:
    """Scale a contour about its own centroid and translate it — simulates trail history
    from a single still frame (no multi-frame capture available in `image` mode)."""
    if len(contour) == 0:
        return contour
    centroid_x = sum(point[0] for point in contour) / len(contour)
    centroid_y = sum(point[1] for point in contour) / len(contour)
    return tuple(
        (
            round(centroid_x + (x - centroid_x) * scale) + offset[0],
            round(centroid_y + (y - centroid_y) * scale) + offset[1],
        )
        for x, y in contour
    )


# --------------------------------------------------------------------------
# Variants
# --------------------------------------------------------------------------
class Variant(StrEnum):
    TRACE_FAITHFUL = "a"
    WIRED_PLEXUS = "b"
    ECHO_SILHOUETTE = "c"


# --------------------------------------------------------------------------
# Drawing constants (int/rounded where OpenCV requires integer thickness).
# --------------------------------------------------------------------------
FACE_FILL_EXPAND_RATIO = 0.15
HEAD_ELLIPSE_UPWARD_EXTEND_RATIO = 0.35
CENSOR_RADIUS_PX = 10
CONTOUR_THICKNESS_PX = 2
ECHO_THICKNESS_PX = 1
WIRE_THICKNESS_PX = 2
HUD_BOX_THICKNESS_PX = 2
HUD_MARKER_SIZE_PX = 7
CANNY_WORK_SIZE_PX = 48  # downscale target (long edge); destroys identity-bearing texture
CANNY_EPSILON_NORM = 0.03
CANNY_MIN_CONTOUR_POINTS = 3
CANNY_MAX_CONTOURS = 10
ANCHOR_MAX_POINTS = 24
PIXELATE_TARGET_BLOCKS = 12  # blocks across the crop's longer edge, not a source pixel size
GRADE_DIM_FACTOR = 0.6
GRADE_SCANLINE_BASE = 0.95
GRADE_SCANLINE_AMPLITUDE = 0.05
GRADE_GRAIN_STD_PX = 0.015 * 255.0
TRACK_MAX_MATCH_DISTANCE_PX = 120.0
MAX_CONSECUTIVE_READ_FAILURES = 30

_RNG = np.random.default_rng()


class TrailTracker:
    """One EchoTrail per tracked face across frames (nearest-centroid matching; the
    detector gives no persistent face ID)."""

    def __init__(
        self, max_match_distance_px: float = TRACK_MAX_MATCH_DISTANCE_PX, maxlen: int = ECHO_MAX_LEN
    ) -> None:
        self._max_match_distance_px = max_match_distance_px
        self._maxlen = maxlen
        self._next_id = 0
        self._centroids: dict[int, Point] = {}
        self._trails: dict[int, EchoTrail] = {}

    def resolve(self, faces: Sequence[DetectedFace]) -> list[EchoTrail]:
        """Match this frame's faces to existing tracks; unmatched tracks are dropped."""
        face_centroids = [box_centroid(face.box) for face in faces]
        track_ids = list(self._centroids.keys())
        track_centroids = [self._centroids[track_id] for track_id in track_ids]
        assignment = match_faces_to_tracks(
            face_centroids, track_ids, track_centroids, self._max_match_distance_px
        )

        new_centroids: dict[int, Point] = {}
        new_trails: dict[int, EchoTrail] = {}
        resolved: list[EchoTrail] = []
        for centroid, matched_id in zip(face_centroids, assignment, strict=True):
            if matched_id is None:
                track_id = self._next_id
                self._next_id += 1
                trail = EchoTrail(self._maxlen)
            else:
                track_id = matched_id
                trail = self._trails[matched_id]
            new_centroids[track_id] = centroid
            new_trails[track_id] = trail
            resolved.append(trail)
        self._centroids = new_centroids
        self._trails = new_trails
        return resolved


def _local_box(box: Box, origin: Point) -> Box:
    x1, y1, x2, y2 = box
    ox, oy = origin
    return (x1 - ox, y1 - oy, x2 - ox, y2 - oy)


def _draw_filled_rounded_rect(canvas: MatLike, box: Box, radius: int, color: ColorBGR) -> None:
    x1, y1, x2, y2 = box
    width = x2 - x1
    height = y2 - y1
    safe_radius = max(0, min(radius, width // 2, height // 2))
    if safe_radius == 0:
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, -1, cv2.LINE_AA)
        return
    top_left, top_right, bottom_right, bottom_left = rounded_rect_corner_centers(box, safe_radius)
    cv2.rectangle(canvas, (x1 + safe_radius, y1), (x2 - safe_radius, y2), color, -1, cv2.LINE_AA)
    cv2.rectangle(canvas, (x1, y1 + safe_radius), (x2, y2 - safe_radius), color, -1, cv2.LINE_AA)
    for center in (top_left, top_right, bottom_right, bottom_left):
        cv2.circle(canvas, center, safe_radius, color, -1, cv2.LINE_AA)


def _new_scratch(canvas: MatLike) -> npt.NDArray[np.uint8]:
    return np.zeros_like(canvas, dtype=np.uint8)


def _blend_and_clear(canvas: MatLike, scratch: npt.NDArray[np.uint8], alpha: float) -> None:
    # OpenCV has no per-primitive alpha: draw onto a black scratch layer, additively
    # blend it in, then clear it so the next layer starts from a clean scratch.
    if alpha > 0.0:
        cv2.addWeighted(canvas, 1.0, scratch, alpha, 0.0, dst=canvas)
    scratch[:] = 0


def _polyline_points(points: Sequence[Point]) -> npt.NDArray[np.int32]:
    return np.asarray(points, dtype=np.int32).reshape((-1, 1, 2))


def _draw_contour_polyline(
    canvas: MatLike, points: Sequence[Point], thickness: int, closed: bool
) -> None:
    pts = _polyline_points(points)
    cv2.polylines(canvas, [pts], closed, COLOR_CONTOUR_BGR, thickness, cv2.LINE_AA)


def _head_contour(local_box: Box) -> tuple[Point, ...]:
    ellipse = head_ellipse_geometry(local_box, HEAD_ELLIPSE_UPWARD_EXTEND_RATIO)
    raw_points = np.asarray(
        cv2.ellipse2Poly(ellipse.center, ellipse.axes, 0, 0, 360, 10), dtype=np.int32
    )
    epsilon = rdp_epsilon_px(local_box)
    approx = cv2.approxPolyDP(raw_points.reshape((-1, 1, 2)), epsilon, True)
    return tuple((int(point[0][0]), int(point[0][1])) for point in approx)


def _largest_contour(contours: Sequence[tuple[Point, ...]]) -> tuple[Point, ...]:
    if len(contours) == 0:
        return ()
    return max(contours, key=len)


def _canny_contours(gray_crop: MatLike, local_box: Box) -> list[tuple[Point, ...]]:
    """Coarse structural edges only: detected on a heavily downscaled copy of the crop so
    fine, identity-bearing texture (skin detail, exact feature shape) never reaches the
    contour extraction — only the rough face/feature layout survives, which is what the
    'wired-plexus' look needs and all that is safe to trace over an opaque fill."""
    height, width = gray_crop.shape[0], gray_crop.shape[1]
    scale = CANNY_WORK_SIZE_PX / max(width, height)
    work_w = max(8, round(width * scale))
    work_h = max(8, round(height * scale))
    small_gray = cv2.resize(gray_crop, (work_w, work_h), interpolation=cv2.INTER_AREA)

    # Auto-threshold from the crop's own median brightness (no single fixed threshold
    # pair suits every skin tone / lighting condition a face crop might have).
    median = float(np.median(small_gray))
    lower = int(max(0.0, 0.66 * median))
    upper = int(min(255.0, 1.33 * median))
    edges = cv2.Canny(small_gray, lower, upper)
    raw_contours, _hierarchy = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    epsilon = rdp_epsilon_px((0, 0, work_w - 1, work_h - 1), CANNY_EPSILON_NORM)
    scale_x = width / work_w
    scale_y = height / work_h
    candidates: list[tuple[float, tuple[Point, ...]]] = []
    for contour in raw_contours:
        if len(contour) < CANNY_MIN_CONTOUR_POINTS:
            continue
        approx = cv2.approxPolyDP(contour, epsilon, False)
        if len(approx) < 2:
            continue
        points = tuple(
            (round(float(point[0][0]) * scale_x), round(float(point[0][1]) * scale_y))
            for point in approx
        )
        candidates.append((cv2.arcLength(approx, False), points))

    candidates.sort(key=lambda candidate: candidate[0], reverse=True)
    return [points for _arc_length, points in candidates[:CANNY_MAX_CONTOURS]]


def _anchor_points(contours: Sequence[tuple[Point, ...]], max_points: int) -> list[Point]:
    all_points = [point for contour in contours for point in contour]
    if len(all_points) <= max_points:
        return all_points
    step = len(all_points) / max_points
    return [all_points[int(index * step)] for index in range(max_points)]


def _pixelate(crop: MatLike, target_blocks_along_long_edge: int) -> MatLike:
    """Mosaic the crop to roughly `target_blocks_along_long_edge` blocks across its longer
    side — resolution-independent, so a large detected face is destroyed just as thoroughly
    as a small one (a fixed source-pixel block size under-pixelates a large face crop)."""
    height, width = crop.shape[0], crop.shape[1]
    block_px = max(1, round(max(width, height) / target_blocks_along_long_edge))
    small_w, small_h = pixelate_dims(width, height, block_px)
    small = cv2.resize(crop, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)


def _apply_grade(crop: MatLike) -> npt.NDArray[np.uint8]:
    """Dim, scanline-modulate, and add grain — the fx-demo full-frame grade, scoped to a crop."""
    graded = crop.astype(np.float32) * GRADE_DIM_FACTOR
    height = graded.shape[0]
    row_norms = np.arange(height, dtype=np.float32) / max(height - 1, 1)
    scanline = np.array(
        [
            scanline_factor(float(row), GRADE_SCANLINE_BASE, GRADE_SCANLINE_AMPLITUDE)
            for row in row_norms
        ],
        dtype=np.float32,
    )
    graded *= scanline[:, np.newaxis, np.newaxis]
    grain = _RNG.normal(0.0, GRADE_GRAIN_STD_PX, size=graded.shape).astype(np.float32)
    graded += grain
    return np.clip(graded, 0.0, 255.0).astype(np.uint8)


def _render_variant_a(
    roi_view: MatLike, local_box: Box, frame_index: int, trail: EchoTrail
) -> None:
    roi_h, roi_w = roi_view.shape[0], roi_view.shape[1]
    canvas_box = (0, 0, roi_w - 1, roi_h - 1)
    _draw_filled_rounded_rect(roi_view, canvas_box, CENSOR_RADIUS_PX, COLOR_FILL_BGR)

    current_contour = _head_contour(local_box)
    if should_snapshot_frame(frame_index):
        trail.push(current_contour)

    scratch = _new_scratch(roi_view)
    for contour, alpha in trail.echoes():
        if len(contour) < 2:
            continue
        _draw_contour_polyline(scratch, contour, ECHO_THICKNESS_PX, closed=True)
        _blend_and_clear(roi_view, scratch, alpha)

    if len(current_contour) >= 2:
        _draw_contour_polyline(roi_view, current_contour, CONTOUR_THICKNESS_PX, closed=True)


def _render_variant_b(
    roi_view: MatLike, local_box: Box, frame_index: int, trail: EchoTrail
) -> None:
    roi_h, roi_w = roi_view.shape[0], roi_view.shape[1]
    # Edges must be read from the pristine crop before the censor fill overwrites it.
    gray = cv2.cvtColor(roi_view, cv2.COLOR_BGR2GRAY)
    contours = _canny_contours(gray, local_box)
    anchors = _anchor_points(contours, ANCHOR_MAX_POINTS)

    combined_contour = _largest_contour(contours)
    if should_snapshot_frame(frame_index):
        trail.push(combined_contour)

    canvas_box = (0, 0, roi_w - 1, roi_h - 1)
    _draw_filled_rounded_rect(roi_view, canvas_box, CENSOR_RADIUS_PX, COLOR_FILL_BGR)

    scratch = _new_scratch(roi_view)
    for echo_contour, alpha in trail.echoes():
        if len(echo_contour) < 2:
            continue
        _draw_contour_polyline(scratch, echo_contour, ECHO_THICKNESS_PX, closed=False)
        _blend_and_clear(roi_view, scratch, alpha)

    for contour in contours:
        if len(contour) < 2:
            continue
        _draw_contour_polyline(roi_view, contour, CONTOUR_THICKNESS_PX, closed=False)

    wires = select_wire_segments(anchors, local_box, WIRE_MAX_DISTANCE_NORM, WIRE_MAX_COUNT)
    for segment in wires:
        cv2.line(scratch, segment.a, segment.b, COLOR_WIRE_BGR, WIRE_THICKNESS_PX, cv2.LINE_AA)
        _blend_and_clear(roi_view, scratch, wire_alpha(segment.strength))


def _render_variant_c(
    roi_view: MatLike, local_box: Box, frame_index: int, trail: EchoTrail
) -> None:
    graded = _apply_grade(_pixelate(roi_view, PIXELATE_TARGET_BLOCKS))
    roi_view[:] = graded

    current_contour = _head_contour(local_box)
    if should_snapshot_frame(frame_index):
        trail.push(current_contour)

    scratch = _new_scratch(roi_view)
    for contour, alpha in trail.echoes():
        if len(contour) < 2:
            continue
        _draw_contour_polyline(scratch, contour, ECHO_THICKNESS_PX, closed=True)
        _blend_and_clear(roi_view, scratch, alpha)


def _draw_label(frame: MatLike, origin: Point, text: str) -> None:
    (text_w, text_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_PLAIN, 1.0, 1)
    x, y = origin
    cv2.rectangle(
        frame,
        (x - LABEL_MARGIN_PX // 2, y - text_h - LABEL_MARGIN_PX // 2),
        (x + text_w + LABEL_MARGIN_PX // 2, y + baseline + LABEL_MARGIN_PX // 2),
        COLOR_LABEL_BG_BGR,
        -1,
    )
    cv2.putText(
        frame, text, (x, y), cv2.FONT_HERSHEY_PLAIN, 1.0, COLOR_LABEL_TEXT_BGR, 1, cv2.LINE_AA
    )


def _draw_hud(frame: MatLike, face: DetectedFace, frame_width: int, frame_height: int) -> None:
    x1, y1, x2, y2 = face.box
    cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_HUD_BOX_BGR, HUD_BOX_THICKNESS_PX, cv2.LINE_AA)
    center = box_centroid(face.box)
    cv2.drawMarker(
        frame, center, COLOR_HUD_MARKER_BGR, cv2.MARKER_CROSS, HUD_MARKER_SIZE_PX, 2, cv2.LINE_AA
    )
    norm_x = center[0] / frame_width
    norm_y = center[1] / frame_height
    _draw_label(frame, label_origin(face.box), f"face x:{norm_x:.3f} y:{norm_y:.3f}")
    stats_origin = (x1, y2 + LABEL_LINE_HEIGHT_PX + LABEL_MARGIN_PX)
    _draw_label(frame, stats_origin, f"score {face.score:.2f}")


def apply_variant_to_face(
    frame: MatLike,
    face: DetectedFace,
    variant: Variant,
    frame_index: int,
    trail: EchoTrail,
    debug_hud: bool = False,
) -> None:
    """Mask one detected face in place: opaque fill (identity-hiding) + the variant's
    vector art. The HUD overlay (tracking box, center marker, labels) is debug-only and
    drawn only when `debug_hud` is set — it is not part of the default mask output."""
    frame_height, frame_width = frame.shape[0], frame.shape[1]
    fill_box = clamp_box(expand_box(face.box, FACE_FILL_EXPAND_RATIO), frame_width, frame_height)
    x1, y1, x2, y2 = fill_box
    if x2 <= x1 or y2 <= y1:
        return
    roi_view = frame[y1 : y2 + 1, x1 : x2 + 1]
    local_box = _local_box(face.box, (x1, y1))

    match variant:
        case Variant.TRACE_FAITHFUL:
            _render_variant_a(roi_view, local_box, frame_index, trail)
        case Variant.WIRED_PLEXUS:
            _render_variant_b(roi_view, local_box, frame_index, trail)
        case Variant.ECHO_SILHOUETTE:
            _render_variant_c(roi_view, local_box, frame_index, trail)
        case _ as unreachable:
            assert_never(unreachable)

    if debug_hud:
        _draw_hud(frame, face, frame_width, frame_height)


def _simulated_trail(
    face: DetectedFace, frame_width: int, frame_height: int, history_frames: int
) -> EchoTrail:
    """Seed an EchoTrail with jittered/scaled copies of the face's head contour so a single
    still image shows the echo-trail look (a still has no real frame history to draw from)."""
    fill_box = clamp_box(expand_box(face.box, FACE_FILL_EXPAND_RATIO), frame_width, frame_height)
    x1, y1, _x2, _y2 = fill_box
    local_box = _local_box(face.box, (x1, y1))
    seed = _head_contour(local_box)

    trail = EchoTrail()
    for step in range(history_frames, 0, -1):
        scale = 1.0 + 0.03 * step
        offset = (step, -step)
        trail.push(jittered_contour(seed, scale, offset))
    return trail


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _variant_output_path(source: Path, variant: Variant) -> Path:
    return source.with_name(f"{source.stem}_variant_{variant.value}{source.suffix}")


@app.command()
def image(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Image to mask.")],
    variant: Annotated[
        Variant, typer.Option(help="Visual variant to apply.")
    ] = Variant.TRACE_FAITHFUL,
    det_size: Annotated[int, typer.Option(help="Square detector input size.")] = 640,
    trail_frames: Annotated[
        int, typer.Option(help="Simulated echo-history frames for the still-image trail look.")
    ] = 4,
    debug_hud: Annotated[
        bool,
        typer.Option(
            "--debug-hud/--no-debug-hud",
            help="Overlay the debug HUD (tracking box, center marker, labels).",
        ),
    ] = False,
) -> None:
    """Detect every face, mask it with the chosen variant, and save an annotated copy."""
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

    frame_height, frame_width = frame.shape[0], frame.shape[1]
    for face in faces:
        trail = _simulated_trail(face, frame_width, frame_height, trail_frames)
        apply_variant_to_face(frame, face, variant, frame_index=0, trail=trail, debug_hud=debug_hud)

    output_path = _variant_output_path(path, variant)
    if not cv2.imwrite(str(output_path), frame):
        print(f"error: could not write {output_path}", file=sys.stderr)
        raise typer.Exit(code=1)
    print(f"annotated copy: {output_path}")


def _label_panel(panel: MatLike, variant: Variant) -> None:
    label = variant.value.upper()
    cv2.rectangle(panel, (0, 0), (64, 34), COLOR_LABEL_BG_BGR, -1)
    cv2.putText(
        panel, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLOR_LABEL_TEXT_BGR, 2, cv2.LINE_AA
    )


@app.command()
def preview(
    path: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, help="Image to compare variants on.")
    ],
    det_size: Annotated[int, typer.Option(help="Square detector input size.")] = 640,
    trail_frames: Annotated[
        int, typer.Option(help="Simulated echo-history frames for the still-image trail look.")
    ] = 4,
    output_dir: Annotated[Path, typer.Option(help="Directory to save the comparison PNG.")] = Path(
        "assets/previews"
    ),
    debug_hud: Annotated[
        bool,
        typer.Option(
            "--debug-hud/--no-debug-hud",
            help="Overlay the debug HUD (tracking box, center marker, labels).",
        ),
    ] = False,
) -> None:
    """Render all three variants side-by-side (labeled A/B/C) for stakeholder review."""
    frame = cv2.imread(str(path))
    if frame is None:
        print(f"error: could not decode image {path}", file=sys.stderr)
        raise typer.Exit(code=1)

    detector = create_detector(det_size)
    print_provider_report(detector)
    faces = detect_faces(detector, frame)
    print(f"faces: {len(faces)}")

    frame_height, frame_width = frame.shape[0], frame.shape[1]
    panels: list[MatLike] = []
    for variant in (Variant.TRACE_FAITHFUL, Variant.WIRED_PLEXUS, Variant.ECHO_SILHOUETTE):
        panel = frame.copy()
        for face in faces:
            trail = _simulated_trail(face, frame_width, frame_height, trail_frames)
            apply_variant_to_face(
                panel, face, variant, frame_index=0, trail=trail, debug_hud=debug_hud
            )
        _label_panel(panel, variant)
        panels.append(panel)

    comparison = np.hstack(panels)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{path.stem}_preview.png"
    if not cv2.imwrite(str(output_path), comparison):
        print(f"error: could not write {output_path}", file=sys.stderr)
        raise typer.Exit(code=1)
    print(f"comparison preview: {output_path}")


@dataclass(frozen=True)
class LiveMaskReport:
    published_frames: int
    end_to_end_fps: float
    effect_ms: LatencySummary | None


def _live_loop(
    capture: cv2.VideoCapture,
    detector: Detector,
    variant: Variant,
    server: SyphonMetalServer,
    duration_s: float,
    flip: bool,
    debug_hud: bool = False,
) -> LiveMaskReport:
    run_loop_pump = make_run_loop_pump()
    meter = FpsMeter(FPS_REPORT_INTERVAL_S)
    tracker = TrailTracker()
    texture: MetalTexture | None = None
    effect_ms: list[float] = []
    consecutive_failures = 0
    frame_index = 0
    deadline = time.monotonic() + duration_s

    while time.monotonic() < deadline:
        ok, frame = capture.read()
        if not ok:
            consecutive_failures += 1
            if consecutive_failures >= MAX_CONSECUTIVE_READ_FAILURES:
                print("error: camera reads keep failing, giving up", file=sys.stderr)
                break
            continue
        consecutive_failures = 0

        faces = detect_faces(detector, frame)
        trails = tracker.resolve(faces)

        effect_started = time.perf_counter()
        for face, trail in zip(faces, trails, strict=True):
            apply_variant_to_face(frame, face, variant, frame_index, trail, debug_hud=debug_hud)
        if len(faces) > 0:
            effect_ms.append((time.perf_counter() - effect_started) * 1000.0 / len(faces))

        rgba = bgr_to_rgba(frame)
        height, width = rgba.shape[0], rgba.shape[1]
        texture = ensure_texture(texture, server.device, width, height)
        copy_image_to_mtl_texture(rgba, texture)
        server.publish_frame_texture(texture, is_flipped=flip)
        run_loop_pump.update_run_loop()
        frame_index += 1

        interval_fps = meter.tick(time.monotonic())
        if interval_fps is not None:
            print(f"fps: {interval_fps:.1f} (faces: {len(faces)})")

    summary = meter.summary()
    return LiveMaskReport(
        published_frames=summary.total_frames,
        end_to_end_fps=summary.mean_fps,
        effect_ms=summarize_latencies(effect_ms),
    )


def _print_latency(label: str, summary: LatencySummary | None) -> None:
    if summary is None:
        print(f"{label}: no samples")
        return
    print(f"{label}: p50 {summary.p50_ms:.2f} ms / p95 {summary.p95_ms:.2f} ms (n={summary.count})")


@app.command()
def live(
    camera: Annotated[int, typer.Option(help="Camera device index (AVFoundation).")] = 0,
    variant: Annotated[
        Variant, typer.Option(help="Visual variant to apply.")
    ] = Variant.TRACE_FAITHFUL,
    duration: Annotated[float, typer.Option(help="Seconds to run.")] = 10.0,
    det_size: Annotated[int, typer.Option(help="Square detector input size.")] = 640,
    server_name: Annotated[str, typer.Option(help="Syphon server name.")] = "web-cam-mask-poc4",
    flip: Annotated[
        bool, typer.Option("--flip/--no-flip", help="Publish frames as vertically flipped.")
    ] = True,
    debug_hud: Annotated[
        bool,
        typer.Option(
            "--debug-hud/--no-debug-hud",
            help="Overlay the debug HUD (tracking box, center marker, labels).",
        ),
    ] = False,
) -> None:
    """Mask every detected face on live camera frames and publish the result to Syphon."""
    detector = create_detector(det_size)
    print_provider_report(detector)

    capture = open_camera(camera)
    if capture is None:
        print(f"error: could not open camera {camera} via AVFoundation", file=sys.stderr)
        raise typer.Exit(code=1)

    server = SyphonMetalServer(server_name)
    try:
        print(
            f"publishing to Syphon server '{server_name}' for {duration:.0f}s "
            f"(variant {variant.value})"
        )
        report = _live_loop(capture, detector, variant, server, duration, flip, debug_hud)
    except KeyboardInterrupt:
        raise typer.Exit(code=130) from None
    finally:
        server.stop()
        capture.release()

    if report.published_frames == 0:
        print("error: no frames were published", file=sys.stderr)
        raise typer.Exit(code=1)
    print(f"published {report.published_frames} frames, end-to-end fps {report.end_to_end_fps:.1f}")
    _print_latency("effect render (per face)", report.effect_ms)


if __name__ == "__main__":
    app()
