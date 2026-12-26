import numpy as np
import pytest

from dashcam_anonymizer.detectors import PLATE, Detections


class ScriptedDetector:
    """Returns pre-scripted detections per call, so pipeline tests need no models."""

    def __init__(self, script: dict[int, list[tuple[float, float, float, float]]], cls: int = PLATE):
        self.script, self.cls, self.calls = script, cls, 0
        self.providers = {"ScriptedDetector": "test"}

    def detect(self, frame: np.ndarray) -> Detections:
        boxes = self.script.get(self.calls, [])
        self.calls += 1
        if not boxes:
            return Detections.empty()
        return Detections(np.array(boxes, np.float32), np.full(len(boxes), 0.9, np.float32),
                          np.full(len(boxes), self.cls, np.int32))


@pytest.fixture
def textured_frame() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
