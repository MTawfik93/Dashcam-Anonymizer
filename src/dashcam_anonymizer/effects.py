"""Anonymization effects applied in-place to image regions."""

from __future__ import annotations

import cv2
import numpy as np

from .config import EffectConfig


def pad_box(xyxy: np.ndarray, padding: float, width: int, height: int) -> tuple[int, int, int, int] | None:
    """Expand a box by ``padding`` of its size on each side, clip to the frame, return ints or None if empty."""
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    pw, ph = (x2 - x1) * padding, (y2 - y1) * padding
    x1, y1 = max(0, int(np.floor(x1 - pw))), max(0, int(np.floor(y1 - ph)))
    x2, y2 = min(width, int(np.ceil(x2 + pw))), min(height, int(np.ceil(y2 + ph)))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return x1, y1, x2, y2


def _blur(roi: np.ndarray, strength: int) -> np.ndarray:
    # Downscale -> blur -> upscale: irreversible, and cost does not grow with box size.
    h, w = roi.shape[:2]
    small_w, small_h = max(1, w // strength), max(1, h // strength)
    small = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_AREA)
    k = max(3, (min(small_w, small_h) // 2) | 1)
    small = cv2.GaussianBlur(small, (k, k), 0)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _pixelate(roi: np.ndarray, blocks: int) -> np.ndarray:
    h, w = roi.shape[:2]
    scale = max(1, blocks) / min(h, w)
    small = cv2.resize(roi, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def _mask(h: int, w: int, shape: str, feather: bool) -> np.ndarray | None:
    """Blend mask for non-rectangular shapes; ``None`` means "replace the whole box"."""
    if shape == "rect":
        return None
    mask = np.zeros((h, w), np.float32)
    cv2.ellipse(mask, (w // 2, h // 2), (max(1, w // 2), max(1, h // 2)), 0, 0, 360, 1.0, -1)
    if feather:
        k = max(3, (min(h, w) // 6) | 1)
        # Soft edge, then boost so the inner ellipse stays fully covered and only the rim fades.
        mask = np.clip(cv2.GaussianBlur(mask, (k, k), 0) * 1.6, 0, 1)
    return mask[..., None]


def apply_effect(frame: np.ndarray, box: tuple[int, int, int, int], cfg: EffectConfig, shape: str = "rect") -> None:
    x1, y1, x2, y2 = box
    roi = frame[y1:y2, x1:x2]
    h, w = roi.shape[:2]
    if cfg.mode == "blur":
        out = _blur(roi, max(2, cfg.blur_strength))
    elif cfg.mode == "pixelate":
        out = _pixelate(roi, cfg.pixel_blocks)
    elif cfg.mode == "solid":
        out = np.empty_like(roi)
        out[:] = cfg.solid_color
    else:
        raise ValueError(f"Unknown effect mode {cfg.mode!r}")
    mask = _mask(h, w, shape, cfg.feather and cfg.mode != "solid")
    if mask is None:
        roi[:] = out
    else:
        roi[:] = (out * mask + roi * (1 - mask)).astype(frame.dtype)
