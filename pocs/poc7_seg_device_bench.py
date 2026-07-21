"""PoC 7: yolo11n-seg person segmentation latency, CPU vs MPS, across resolutions.

Measures steady-state predict() latency for PersonSegmenter's exact call shape
(classes=[0], retina_masks=True, verbose=False) with device="cpu" vs device="mps",
at 1280x720 and 1920x1080. Also checks mask-shape/aspect parity (the same check
PersonSegmenter enforces) and CPU-vs-MPS mask IoU, plus fallback-warning capture
and an optional half=True (FP16) MPS trial.

pexels CLI is not installed in this sandbox, so the source image falls back to
ultralytics' bundled bus.jpg (4 full-body persons, 810x1080) instead of a fresh
Pexels download; see the report for this substitution.
"""

import math
import statistics
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
import torch
from cv2.typing import MatLike
from ultralytics import YOLO

from ravioli.core.detection import PERSON_CLASS_ID, combine_person_masks

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE_IMAGE = (
    REPO_ROOT
    / ".venv/lib/python3.12/site-packages/ultralytics/assets/bus.jpg"
)
MODEL_PATH = REPO_ROOT / "yolo11n-seg.pt"

WARMUP_RUNS = 5
MEASURED_RUNS = 30
RESOLUTIONS: tuple[tuple[int, int], ...] = ((1280, 720), (1920, 1080))
DEVICES: tuple[str, ...] = ("cpu", "mps")
IOU_EQUIVALENT_THRESHOLD = 0.95


@dataclass(frozen=True)
class LatencyStats:
    mean_ms: float
    p50_ms: float
    p95_ms: float
    hz: float


def _nearest_rank(sorted_samples: list[float], percentile: float) -> float:
    rank = math.ceil(percentile / 100.0 * len(sorted_samples))
    return sorted_samples[max(rank, 1) - 1]


def summarize(samples_ms: list[float]) -> LatencyStats:
    ordered = sorted(samples_ms)
    mean_ms = statistics.mean(ordered)
    return LatencyStats(
        mean_ms=mean_ms,
        p50_ms=_nearest_rank(ordered, 50.0),
        p95_ms=_nearest_rank(ordered, 95.0),
        hz=1000.0 / mean_ms,
    )


def load_frame(width: int, height: int) -> MatLike:
    source = cv2.imread(str(SOURCE_IMAGE))
    if source is None:
        raise RuntimeError(f"failed to read source image: {SOURCE_IMAGE}")
    return cv2.resize(source, (width, height), interpolation=cv2.INTER_LINEAR)


def run_predict(
    model: YOLO, frame: MatLike, device: str, *, half: bool = False
) -> object:
    return model.predict(  # pyright: ignore[reportUnknownMemberType]
        frame,
        classes=[PERSON_CLASS_ID],
        retina_masks=True,
        verbose=False,
        device=device,
        half=half,
    )[0]


def extract_masks(result: object) -> npt.NDArray[np.float32] | None:
    masks = getattr(result, "masks", None)
    if masks is None:
        return None
    raw = masks.data
    raw_np = raw.cpu().numpy() if isinstance(raw, torch.Tensor) else raw
    return raw_np.astype(np.float32)


def bench_predict(
    model: YOLO, frame: MatLike, device: str
) -> tuple[LatencyStats, npt.NDArray[np.float32] | None]:
    for _ in range(WARMUP_RUNS):
        run_predict(model, frame, device)

    samples_ms: list[float] = []
    last_masks: npt.NDArray[np.float32] | None = None
    for _ in range(MEASURED_RUNS):
        start = time.perf_counter()
        result = run_predict(model, frame, device)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        samples_ms.append(elapsed_ms)
        last_masks = extract_masks(result)

    return summarize(samples_ms), last_masks


def mask_shape_report(
    masks: npt.NDArray[np.float32] | None, frame: MatLike
) -> str:
    if masks is None:
        return "masks=None"
    frame_h, frame_w = frame.shape[:2]
    mask_h, mask_w = masks.shape[1], masks.shape[2]
    frame_aspect = frame_w / frame_h
    mask_aspect = mask_w / mask_h
    aspect_ok = abs(frame_aspect - mask_aspect) < 0.02
    return (
        f"instances={masks.shape[0]} mask_hw=({mask_h},{mask_w}) "
        f"frame_hw=({frame_h},{frame_w}) aspect_match={aspect_ok}"
    )


def union_mask(
    masks: npt.NDArray[np.float32] | None, out_size: tuple[int, int]
) -> npt.NDArray[np.uint8]:
    if masks is None:
        width, height = out_size
        return np.zeros((height, width), dtype=np.uint8)
    return combine_person_masks(masks, out_size)


def iou(mask_a: npt.NDArray[np.uint8], mask_b: npt.NDArray[np.uint8]) -> float:
    a = mask_a > 0
    b = mask_b > 0
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    intersection = np.logical_and(a, b).sum()
    return float(intersection) / float(union)


def try_half_mps(model: YOLO, frame: MatLike) -> str:
    try:
        for _ in range(3):
            run_predict(model, frame, "mps", half=True)
        samples_ms: list[float] = []
        for _ in range(MEASURED_RUNS):
            start = time.perf_counter()
            run_predict(model, frame, "mps", half=True)
            samples_ms.append((time.perf_counter() - start) * 1000.0)
        stats = summarize(samples_ms)
        return (
            f"half=True MPS OK: mean={stats.mean_ms:.2f}ms p50={stats.p50_ms:.2f}ms "
            f"p95={stats.p95_ms:.2f}ms hz={stats.hz:.1f}"
        )
    except Exception as exc:  # noqa: BLE001 - PoC wants the exact failure surfaced
        return f"half=True MPS FAILED: {type(exc).__name__}: {exc}"


def main() -> None:
    print(f"source image: {SOURCE_IMAGE} (exists={SOURCE_IMAGE.exists()})")
    print(f"model path: {MODEL_PATH} (exists={MODEL_PATH.exists()})")
    print(f"torch: {torch.__version__} mps_available={torch.backends.mps.is_available()}")
    print()

    frames = {res: load_frame(*res) for res in RESOLUTIONS}

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        models = {device: YOLO(str(MODEL_PATH)) for device in DEVICES}

        results: dict[tuple[str, tuple[int, int]], LatencyStats] = {}
        masks_by_condition: dict[tuple[str, tuple[int, int]], npt.NDArray[np.float32] | None] = {}

        for device in DEVICES:
            for res in RESOLUTIONS:
                stats, masks = bench_predict(models[device], frames[res], device)
                results[(device, res)] = stats
                masks_by_condition[(device, res)] = masks

    print("=== Latency table (device x resolution) ===")
    header = (
        f"{'device':<6} {'resolution':<12} {'mean_ms':>9} {'p50_ms':>9} {'p95_ms':>9} {'hz':>7}"
    )
    print(header)
    print("-" * len(header))
    for device in DEVICES:
        for res in RESOLUTIONS:
            stats = results[(device, res)]
            res_label = f"{res[0]}x{res[1]}"
            print(
                f"{device:<6} {res_label:<12} {stats.mean_ms:9.2f} {stats.p50_ms:9.2f} "
                f"{stats.p95_ms:9.2f} {stats.hz:7.1f}"
            )
    print()

    print("=== CPU vs MPS speedup ===")
    for res in RESOLUTIONS:
        cpu_mean = results[("cpu", res)].mean_ms
        mps_mean = results[("mps", res)].mean_ms
        speedup = cpu_mean / mps_mean
        res_label = f"{res[0]}x{res[1]}"
        print(
            f"{res_label:<12} cpu_mean={cpu_mean:.2f}ms mps_mean={mps_mean:.2f}ms "
            f"speedup={speedup:.2f}x"
        )
    print()

    print("=== Mask shape/aspect check (production PersonSegmenter's ValueError condition) ===")
    for device in DEVICES:
        for res in RESOLUTIONS:
            masks = masks_by_condition[(device, res)]
            res_label = f"{res[0]}x{res[1]}"
            print(f"{device:<6} {res_label:<12} {mask_shape_report(masks, frames[res])}")
    print()

    print("=== CPU vs MPS mask IoU (union mask, out_size = frame size) ===")
    for res in RESOLUTIONS:
        out_size = res
        cpu_union = union_mask(masks_by_condition[("cpu", res)], out_size)
        mps_union = union_mask(masks_by_condition[("mps", res)], out_size)
        score = iou(cpu_union, mps_union)
        res_label = f"{res[0]}x{res[1]}"
        equivalent = score > IOU_EQUIVALENT_THRESHOLD
        print(
            f"{res_label:<12} iou={score:.4f} "
            f"equivalent(>{IOU_EQUIVALENT_THRESHOLD})={equivalent}"
        )
    print()

    print("=== Captured warnings during MPS/CPU predict calls ===")
    if len(caught) == 0:
        print("none")
    else:
        for w in caught:
            print(f"{w.category.__name__}: {w.message}")
    print()

    print("=== half=True (FP16) MPS trial (1280x720) ===")
    print(try_half_mps(models["mps"], frames[(1280, 720)]))


if __name__ == "__main__":
    main()
