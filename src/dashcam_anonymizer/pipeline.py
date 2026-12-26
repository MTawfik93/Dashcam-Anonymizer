"""End-to-end anonymization of images and videos."""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from .config import AnonymizerConfig
from .detectors import CLASS_NAMES, FACE, HEAD, PLATE, Detector, build_detector
from .effects import apply_effect, pad_box
from .temporal import DETECTED, Region, TemporalSmoother
from .video import VideoReader, VideoWriter

LOGGER = logging.getLogger(__name__)

# BGR colours for debug overlays.
COLORS = {FACE: (80, 200, 255), PLATE: (60, 220, 90), HEAD: (255, 140, 60)}


@dataclass
class VideoReport:
    input: str
    output: str
    width: int
    height: int
    fps: float
    frames: int
    duration_s: float
    processing_s: float
    processing_fps: float
    detector_ms_per_frame: float
    regions_by_class: dict[str, int] = field(default_factory=dict)
    regions_by_source: dict[str, int] = field(default_factory=dict)
    tracks_by_class: dict[str, int] = field(default_factory=dict)
    providers: dict[str, str] = field(default_factory=dict)
    output_streams: list[str] = field(default_factory=list)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


class Anonymizer:
    def __init__(self, cfg: AnonymizerConfig | None = None, detector: Detector | None = None):
        self.cfg = (cfg or AnonymizerConfig()).validate()
        self.detector = detector if detector is not None else build_detector(self.cfg)
        self._style = {
            FACE: (self.cfg.faces.padding, self.cfg.faces.shape),
            PLATE: (self.cfg.plates.padding, self.cfg.plates.shape),
            HEAD: (self.cfg.person_heads.padding, self.cfg.person_heads.shape),
        }

    # ------------------------------------------------------------------ frames
    def render(self, frame: np.ndarray, regions: list[Region], debug: bool = False) -> np.ndarray:
        """Return a copy of ``frame`` with ``regions`` anonymized (and outlined when ``debug``)."""
        out = frame.copy()
        h, w = out.shape[:2]
        for r in regions:
            padding, shape = self._style[r.cls]
            box = pad_box(r.xyxy, padding, w, h)
            if box is None:
                continue
            apply_effect(out, box, self.cfg.effect, shape)
            if debug:
                color = COLORS[r.cls]
                thickness = 2 if r.source == DETECTED else 1
                cv2.rectangle(out, box[:2], box[2:], color, thickness, cv2.LINE_AA)
                label = CLASS_NAMES[r.cls] if r.source == DETECTED else f"{CLASS_NAMES[r.cls]}*"
                cv2.putText(out, label, (box[0], max(12, box[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1,
                            cv2.LINE_AA)
        return out

    def process_image(self, image: np.ndarray, debug: bool = False) -> tuple[np.ndarray, list[Region]]:
        dets = self.detector.detect(image)
        regions = [Region(b, int(c), -1, DETECTED, float(s))
                   for b, c, s in zip(dets.xyxy, dets.classes, dets.scores, strict=True)]
        return self.render(image, regions, debug), regions

    def process_image_file(self, src: str | Path, dst: str | Path, debug: bool = False) -> list[Region]:
        image = cv2.imread(str(src))
        if image is None:
            raise OSError(f"Cannot read image: {src}")
        out, regions = self.process_image(image, debug)
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(dst), out):
            raise OSError(f"Cannot write image: {dst}")
        return regions

    # ------------------------------------------------------------------ videos
    def process_video(
        self,
        src: str | Path,
        dst: str | Path,
        debug: bool = False,
        side_by_side: bool = False,
        progress: bool = True,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> VideoReport:
        cfg = self.cfg
        by_class: Counter[str] = Counter()
        by_source: Counter[str] = Counter()
        det_time = 0.0
        det_calls = 0
        written = 0
        start = time.perf_counter()

        with VideoReader(src, cfg.video.max_seconds) as reader:
            info = reader.info
            smoother = TemporalSmoother(cfg.temporal, frame_size=(info.width, info.height))
            out_info = info
            if side_by_side:
                out_info = type(info)(info.width * 2, info.height, info.fps, info.frame_count)
            writer = VideoWriter(dst, out_info, cfg.video, source=src)

            def emit(items):
                nonlocal written
                for _, original, regions in items:
                    for r in regions:
                        by_class[CLASS_NAMES[r.cls]] += 1
                        by_source[r.source] += 1
                    frame = self.render(original, regions, debug)
                    if side_by_side:
                        frame = np.hstack([original, frame])
                    writer.write(frame)
                    written += 1
                    if on_progress:
                        on_progress(written, info.frame_count)

            bar = tqdm(total=info.frame_count or None, unit="frame", disable=not progress, desc=Path(src).name)
            try:
                for index, frame in enumerate(reader):
                    dets = None
                    if index % cfg.temporal.detect_every == 0:
                        t0 = time.perf_counter()
                        dets = self.detector.detect(frame)
                        det_time += time.perf_counter() - t0
                        det_calls += 1
                    emit(smoother.push(index, frame, dets))
                    bar.update(1)
                emit(smoother.flush())
            except BaseException:
                bar.close()
                writer.__exit__(*(Exception, None, None))  # best-effort cleanup, keep the original error
                raise
            bar.close()
            writer.close()

        elapsed = time.perf_counter() - start
        return VideoReport(
            input=str(src), output=str(dst), width=info.width, height=info.height, fps=round(info.fps, 3),
            frames=written, duration_s=round(written / info.fps, 2), processing_s=round(elapsed, 2),
            processing_fps=round(written / elapsed, 2) if elapsed else 0.0,
            detector_ms_per_frame=round(1000 * det_time / max(1, det_calls), 2),
            regions_by_class=dict(by_class), regions_by_source=dict(by_source),
            tracks_by_class={CLASS_NAMES[k]: v for k, v in smoother.tracks_by_class.items()},
            providers=getattr(self.detector, "providers", {}),
            output_streams=writer.remuxed_streams,
        )
