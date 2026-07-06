from pathlib import Path

import numpy as np
from poc2_face_detection import (
    DetectedFace,
    LatencySummary,
    annotated_image_path,
    clamp_box,
    face_from_detection,
    label_origin,
    summarize_latencies,
)


class TestClampBox:
    def test_box_inside_frame_is_unchanged(self) -> None:
        assert clamp_box((10, 20, 30, 40), frame_width=100, frame_height=100) == (10, 20, 30, 40)

    def test_negative_coordinates_clamp_to_zero(self) -> None:
        assert clamp_box((-5, -10, 30, 40), frame_width=100, frame_height=100) == (0, 0, 30, 40)

    def test_overshoot_clamps_to_last_pixel(self) -> None:
        assert clamp_box((10, 20, 150, 260), frame_width=100, frame_height=200) == (10, 20, 99, 199)

    def test_fully_outside_box_collapses_to_edge(self) -> None:
        assert clamp_box((-30, -40, -10, -20), frame_width=100, frame_height=100) == (0, 0, 0, 0)


class TestFaceFromDetection:
    def test_maps_bbox_score_and_landmarks(self) -> None:
        bbox = np.array([10.4, 20.6, 30.2, 40.5], dtype=np.float32)
        kps = np.array([[12.4, 22.6], [28.5, 22.4]], dtype=np.float32)
        face = face_from_detection(bbox, 0.87, kps, frame_width=100, frame_height=100)
        assert face == DetectedFace(
            box=(10, 21, 30, 40),
            score=0.87,
            landmarks=((12, 23), (28, 22)),
        )

    def test_score_is_a_python_float(self) -> None:
        bbox = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        face = face_from_detection(bbox, np.float32(0.5), None, frame_width=10, frame_height=10)
        assert type(face.score) is float

    def test_bbox_outside_frame_is_clamped(self) -> None:
        bbox = np.array([-4.2, -1.9, 205.7, 130.0], dtype=np.float32)
        face = face_from_detection(bbox, 0.9, None, frame_width=200, frame_height=120)
        assert face.box == (0, 0, 199, 119)

    def test_missing_landmarks_map_to_empty_tuple(self) -> None:
        bbox = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        face = face_from_detection(bbox, 0.5, None, frame_width=10, frame_height=10)
        assert face.landmarks == ()

    def test_landmarks_outside_frame_are_clamped(self) -> None:
        bbox = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        kps = np.array([[-3.0, 5.0], [12.0, 99.0]], dtype=np.float32)
        face = face_from_detection(bbox, 0.5, kps, frame_width=10, frame_height=10)
        assert face.landmarks == ((0, 5), (9, 9))


class TestSummarizeLatencies:
    def test_empty_samples_yield_none(self) -> None:
        assert summarize_latencies([]) is None

    def test_single_sample_is_both_percentiles(self) -> None:
        assert summarize_latencies([7.5]) == LatencySummary(count=1, p50_ms=7.5, p95_ms=7.5)

    def test_percentiles_use_nearest_rank_on_sorted_samples(self) -> None:
        samples = [float(v) for v in range(100, 0, -1)]  # 100..1, deliberately unsorted
        summary = summarize_latencies(samples)
        assert summary == LatencySummary(count=100, p50_ms=50.0, p95_ms=95.0)

    def test_small_sample_percentiles(self) -> None:
        summary = summarize_latencies([4.0, 1.0, 3.0, 2.0])
        assert summary == LatencySummary(count=4, p50_ms=2.0, p95_ms=4.0)


class TestAnnotatedImagePath:
    def test_suffix_is_preserved(self) -> None:
        source = Path("/photos/zidane.jpg")
        assert annotated_image_path(source) == Path("/photos/zidane_annotated.jpg")

    def test_relative_path_stays_relative(self) -> None:
        assert annotated_image_path(Path("face.png")) == Path("face_annotated.png")


class TestLabelOrigin:
    def test_label_sits_above_the_box(self) -> None:
        assert label_origin((10, 50, 40, 90)) == (10, 44)

    def test_label_moves_inside_when_box_touches_top(self) -> None:
        assert label_origin((10, 3, 40, 90)) == (10, 19)
