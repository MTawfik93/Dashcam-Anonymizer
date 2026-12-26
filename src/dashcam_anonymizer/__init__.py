"""Dashcam Anonymizer: blur faces and license plates in dashcam footage."""

from .config import AnonymizerConfig
from .detectors import CLASS_NAMES, Detections

__all__ = ["AnonymizerConfig", "Anonymizer", "CLASS_NAMES", "Detections", "FolderSource", "LiveSession"]
__version__ = "0.1.0"


def __getattr__(name: str):
    # Lazy import keeps `import dashcam_anonymizer` light (no model loading until needed).
    if name == "Anonymizer":
        from .pipeline import Anonymizer

        return Anonymizer
    if name in ("LiveSession", "FolderSource"):
        from . import live

        return getattr(live, name)
    raise AttributeError(name)
