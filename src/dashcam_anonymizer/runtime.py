"""ONNX Runtime provider selection and model file management."""

from __future__ import annotations

import logging
import os
import shutil
import urllib.request
from functools import lru_cache
from pathlib import Path

import onnxruntime as ort

LOGGER = logging.getLogger(__name__)

CACHE_DIR = Path(os.environ.get("DASHCAM_ANONYMIZER_CACHE", Path.home() / ".cache" / "dashcam-anonymizer"))

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)


@lru_cache(maxsize=1)
def _cuda_build_available() -> bool:
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        return False
    # onnxruntime-gpu >= 1.21 can load CUDA/cuDNN from the pip `nvidia-*` wheels.
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception as exc:  # noqa: BLE001 - best effort; session creation falls back to CPU
            LOGGER.debug("preload_dlls failed: %s", exc)
    return True


def providers_for(device: str) -> list[str]:
    """Execution providers for ``device`` (auto | cuda | cpu), always ending with CPU as a fallback.

    ONNX Runtime silently falls back to the next provider if CUDA fails to initialise, so callers should
    report ``session.get_providers()[0]`` as the provider actually in use.
    """
    if device == "cpu" or not _cuda_build_available():
        if device == "cuda":
            LOGGER.warning("CUDA requested but this ONNX Runtime build has no CUDA provider; using CPU.")
        return ["CPUExecutionProvider"]
    # Keep ORT's own log quiet; a failed CUDA init is reported once via the active provider instead.
    ort.set_default_logger_severity(3)
    return ["CUDAExecutionProvider", "CPUExecutionProvider"]


def download(url: str, dest: Path) -> Path:
    if dest.is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    LOGGER.info("Downloading %s -> %s", url, dest)
    with urllib.request.urlopen(url, timeout=60) as response, open(tmp, "wb") as out:
        shutil.copyfileobj(response, out)
    tmp.replace(dest)
    return dest


def yunet_model_path(configured: str = "") -> Path:
    if configured:
        path = Path(configured)
        if not path.is_file():
            raise FileNotFoundError(f"Face model not found: {path}")
        return path
    return download(YUNET_URL, CACHE_DIR / "face_detection_yunet_2023mar.onnx")
