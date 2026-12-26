"""Typed configuration with YAML overrides.

Every field has a sensible default, so ``AnonymizerConfig()`` works out of the box. A YAML file only needs the
keys it wants to change, e.g.::

    effect:
      mode: pixelate
    plates:
      tiles: [2, 1]
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

EFFECT_MODES = ("blur", "pixelate", "solid")
SHAPES = ("rect", "ellipse")


@dataclass
class FaceConfig:
    enabled: bool = True
    # Empty = download YuNet (MIT) from the OpenCV model zoo into the local cache on first use.
    model_path: str = ""
    # YuNet scores real faces > 0.8; stop signs and car rears in dashcam footage land around 0.55-0.6.
    score_threshold: float = 0.7
    nms_threshold: float = 0.3
    # Detection resolution relative to the frame. 0.75 still finds ~14 px faces at 1080p; smaller faces belong
    # to distant pedestrians, which the person-head fallback covers. Use 1.0+ for close-range footage.
    input_scale: float = 0.75
    padding: float = 0.25
    shape: str = "ellipse"


@dataclass
class PlateConfig:
    enabled: bool = True
    model: str = "yolo-v9-t-640-license-plate-end2end"
    score_threshold: float = 0.25
    # SAHI-style slicing [cols, rows]. Dashcam plates are tiny after a 640px resize; 2x1 tiles roughly
    # double their pixel footprint at ~2x the plate-detector cost.
    tiles: tuple[int, int] = (2, 1)
    tile_overlap: float = 0.15
    # Second pass: run the plate detector on each vehicle crop found by the scene detector. A distant plate
    # that is 20 px wide in the full frame becomes ~5x larger inside its car's crop.
    vehicle_guided: bool = True
    # Inside a vehicle crop a plate is a priori likely, so a lower threshold is used, combined with a
    # geometric prior (plausible aspect ratio, lower part of the vehicle) to keep false positives down.
    vehicle_score_threshold: float = 0.1
    min_vehicle_px: int = 28
    max_vehicle_crops: int = 6
    padding: float = 0.15
    shape: str = "rect"


@dataclass
class SceneConfig:
    """COCO object detector shared by vehicle-guided plate search and the pedestrian head fallback."""

    model: str = "rf-detr-small-512-coco"
    score_threshold: float = 0.35
    # Vehicle boxes wider than this fraction of the frame are the camera's own hood/bumper and are ignored.
    ego_max_width: float = 0.6


@dataclass
class PersonHeadConfig:
    """Fallback for pedestrians whose faces are too small for the face detector.

    The scene detector finds people and the head region (top of each person box) is anonymized when the
    person is shorter than ``max_person_height`` pixels.
    """

    enabled: bool = True
    # Stricter than the scene threshold: distant poles and signs are easily mistaken for small people.
    score_threshold: float = 0.5
    max_person_height: int = 260
    head_fraction: float = 0.22
    padding: float = 0.1
    shape: str = "ellipse"


@dataclass
class TemporalConfig:
    enabled: bool = True
    # Run detectors on every N-th frame; intermediate frames are interpolated from the tracks.
    detect_every: int = 1
    iou_threshold: float = 0.15
    # Missed-detection gap (frames) bridged by linear interpolation between two observations.
    max_gap: int = 12
    # Frames a track keeps being anonymized after its last detection (covers trailing misses).
    hold_forward: int = 8
    # Frames before a track's first detection that are anonymized retroactively (covers late pickup).
    hold_backward: int = 6
    # Box growth per held frame, to cover motion while no detection is available.
    hold_growth: float = 0.04
    # Tracks with fewer detections than this are dropped (1 = recall-first, every detection counts).
    min_hits: int = 1


@dataclass
class EffectConfig:
    mode: str = "blur"
    # Blur: downscale factor before gaussian smoothing (higher = stronger, cheaper).
    blur_strength: int = 12
    # Pixelate: number of blocks along the shorter box side.
    pixel_blocks: int = 6
    solid_color: tuple[int, int, int] = (32, 32, 32)
    feather: bool = True


@dataclass
class VideoConfig:
    codec: str = "libx264"  # or h264_nvenc on NVIDIA GPUs
    crf: int = 23
    preset: str = "medium"
    copy_audio: bool = True
    # Try to carry dashcam GPS/subtitle/data streams over to the output container.
    copy_data_streams: bool = True
    max_seconds: float | None = None


@dataclass
class AnonymizerConfig:
    device: str = "auto"  # auto | cuda | cpu
    faces: FaceConfig = field(default_factory=FaceConfig)
    plates: PlateConfig = field(default_factory=PlateConfig)
    scene: SceneConfig = field(default_factory=SceneConfig)
    person_heads: PersonHeadConfig = field(default_factory=PersonHeadConfig)
    temporal: TemporalConfig = field(default_factory=TemporalConfig)
    effect: EffectConfig = field(default_factory=EffectConfig)
    video: VideoConfig = field(default_factory=VideoConfig)

    def validate(self) -> AnonymizerConfig:
        if self.effect.mode not in EFFECT_MODES:
            raise ValueError(f"effect.mode must be one of {EFFECT_MODES}, got {self.effect.mode!r}")
        for name in ("faces", "plates", "person_heads"):
            shape = getattr(self, name).shape
            if shape not in SHAPES:
                raise ValueError(f"{name}.shape must be one of {SHAPES}, got {shape!r}")
        t = self.temporal
        if t.detect_every < 1:
            raise ValueError("temporal.detect_every must be >= 1")
        if t.enabled and t.max_gap < t.detect_every:
            raise ValueError("temporal.max_gap must be >= temporal.detect_every so skipped frames are filled")
        if not t.enabled and t.detect_every != 1:
            raise ValueError("temporal.detect_every > 1 requires temporal.enabled (skipped frames are interpolated)")
        if self.device not in ("auto", "cuda", "cpu"):
            raise ValueError("device must be auto, cuda or cpu")
        return self

    @property
    def needs_scene(self) -> bool:
        return self.person_heads.enabled or (self.plates.enabled and self.plates.vehicle_guided)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> AnonymizerConfig:
        return _build(cls, data or {}).validate()

    @classmethod
    def from_yaml(cls, path: str | Path) -> AnonymizerConfig:
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(yaml.safe_load(f))


def _build(cls: type, data: dict[str, Any]) -> Any:
    known = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ValueError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    defaults = cls()
    for name, value in data.items():
        default = getattr(defaults, name)
        if is_dataclass(default):
            kwargs[name] = _build(type(default), value or {})
        elif isinstance(default, tuple) and value is not None:
            kwargs[name] = tuple(value)
        else:
            kwargs[name] = value
    return cls(**kwargs)
