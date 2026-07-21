"""Person segmentation (yolo11n-seg) and mask utilities."""

from typing import Literal

import cv2
import numpy as np
import numpy.typing as npt
import torch
from cv2.typing import MatLike
from ultralytics import YOLO

PERSON_CLASS_ID = 0
MASK_BINARY_THRESHOLD = 0.5
SEG_MODEL_PATH = "yolo11n-seg.pt"
MASK_ASPECT_TOLERANCE = 0.02

SegDevice = Literal["cpu", "mps"]


def resolve_seg_device() -> SegDevice:
    """Apple GPU (MPS) が使えるならそれを、なければ CPU を返す。"""
    if not torch.backends.mps.is_available():
        return "cpu"
    return "mps"


def combine_person_masks(
    masks: npt.NDArray[np.float32], out_size: tuple[int, int]
) -> npt.NDArray[np.uint8]:
    """インスタンスマスク群の和集合を 0/255 の uint8 で out_size=(w, h) に返す。"""
    width, height = out_size
    if masks.shape[0] == 0:
        return np.zeros((height, width), dtype=np.uint8)
    union = (masks.max(axis=0) >= MASK_BINARY_THRESHOLD).astype(np.uint8) * 255
    # INTER_AREA averages every full-res pixel that falls in each working cell, so a
    # limb thinner than one working px still leaves a nonzero average there (INTER_NEAREST
    # would sample a single point per cell and could skip it entirely). Thresholding
    # any partial coverage back up to 255 masks the whole cell — "hide too much" is the
    # safe direction for privacy, never "hide too little".
    resized = cv2.resize(union, (width, height), interpolation=cv2.INTER_AREA)
    binarized = (resized > 0).astype(np.uint8) * 255
    return binarized


def dilate_mask(mask: npt.NDArray[np.uint8], radius_px: int) -> npt.NDArray[np.uint8]:
    """マスクを楕円カーネルで膨張させる(非同期セグの鮮度ズレを「隠しすぎ」側に倒す)。"""
    if radius_px <= 0:
        return mask
    size = 2 * radius_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return np.ascontiguousarray(cv2.dilate(mask, kernel), dtype=np.uint8)


class PersonSegmenter:
    """yolo11n-seg の person セグメンテーション。初回 predict でモデルを自動 DL する。"""

    def __init__(self, model_path: str = SEG_MODEL_PATH, *, device: SegDevice) -> None:
        self._model = YOLO(model_path)
        self._device = device

    def person_mask(self, frame_bgr: MatLike, out_size: tuple[int, int]) -> npt.NDArray[np.uint8]:
        # retina_masks=True asks ultralytics to upsample masks.data to the ORIGINAL
        # frame shape instead of leaving them in letterboxed model-input space (which
        # includes padding rows/cols) — without it, combine_person_masks' resize to
        # out_size compresses the mask vertically/horizontally and leaks unmasked
        # strips past the real head/feet extents.
        # device is passed per predict() call rather than moved once via model.to() —
        # PoC7 measured the per-call form and confirmed the 2.1-2.9x MPS speedup there.
        result = self._model.predict(  # pyright: ignore[reportUnknownMemberType]
            frame_bgr,
            classes=[PERSON_CLASS_ID],
            retina_masks=True,
            verbose=False,
            device=self._device,
        )[0]
        if result.masks is None:
            width, height = out_size
            return np.zeros((height, width), dtype=np.uint8)
        raw = result.masks.data
        raw_np = raw.cpu().numpy() if isinstance(raw, torch.Tensor) else raw
        masks = raw_np.astype(np.float32)

        frame_h, frame_w = frame_bgr.shape[:2]
        mask_h, mask_w = masks.shape[1], masks.shape[2]
        frame_aspect = frame_w / frame_h
        mask_aspect = mask_w / mask_h
        if abs(frame_aspect - mask_aspect) >= MASK_ASPECT_TOLERANCE:
            raise ValueError(
                "person mask aspect ratio does not match frame aspect ratio "
                f"(frame={frame_w}x{frame_h} aspect={frame_aspect:.4f}, "
                f"mask={mask_w}x{mask_h} aspect={mask_aspect:.4f}); "
                "expected retina_masks=True to return frame-shaped masks"
            )
        return combine_person_masks(masks, out_size)
