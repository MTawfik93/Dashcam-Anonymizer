"""Recall-first temporal smoothing of per-frame detections.

Frame-level detectors flicker: a plate is found in frames 10, 11, 14 and 15 but missed in 12-13, so a naive
pipeline leaks it for two frames. For anonymization a single leaked frame is a failure, so this module trades a
small, fixed latency for temporal coverage:

* a lightweight tracker links detections over time: IoU against a decelerating-motion prediction, with a
  centre-distance fallback for small, fast objects (a 12 px plate on an overtaking car has zero IoU between
  consecutive frames),
* gaps of up to ``max_gap`` frames between two observations are filled by linear interpolation,
* new tracks are applied retroactively to the ``hold_backward`` frames before their first detection,
* lost tracks keep being anonymized for ``hold_forward`` frames. The held box follows the object's motion, never gets
  smaller than its recent detections, and stretches over the range of positions the object may have reached.

To edit the past, frames are held in a delay buffer of ``max(max_gap, hold_backward)`` frames and released
once no future observation can change them.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .config import TemporalConfig
from .detectors import Detections

DETECTED, INTERPOLATED, HELD = "detected", "interpolated", "held"


@dataclass
class Region:
    xyxy: np.ndarray
    cls: int
    track_id: int
    source: str
    score: float = 0.0


@dataclass
class _Frame:
    index: int
    payload: Any
    boxes: dict[int, tuple[np.ndarray, str, float]] = field(default_factory=dict)


@dataclass
class _Track:
    id: int
    cls: int
    first: int
    last: int
    box: np.ndarray
    score: float
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2, np.float32))  # of the centre, px/frame
    hits: int = 1
    sizes: deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=3))  # (width, height) of recent detections

    def __post_init__(self) -> None:
        self.sizes.append(self.box[2:] - self.box[:2])

    def observe(self, index: int, box: np.ndarray, score: float) -> None:
        velocity = (center(box) - center(self.box)) / (index - self.last)
        # The previous estimate is damped first: by now the object should have slowed down.
        self.velocity = velocity if self.hits == 1 else 0.5 * DAMPING * self.velocity + 0.5 * velocity
        self.box, self.last, self.score = box, index, score
        self.sizes.append(box[2:] - box[:2])
        self.hits += 1

    def predict(self, index: int, damping: float | None = None) -> np.ndarray:
        """Last box moved along the track's motion.

        Only the centre moves. Extrapolating the corners separately would turn one partial detection of a plate into
        a box that shrinks to nothing.
        """
        return self.box + np.tile(self.velocity * travel(index - self.last, damping or DAMPING), 2)

    def cover(self, index: int) -> np.ndarray:
        """Box for a frame without a detection: everywhere the object can be if it slows down a little or a lot."""
        half = np.max(self.sizes, axis=0) / 2
        near, far = (center(self.predict(index, d)) for d in DAMPING_RANGE)
        return np.concatenate([np.minimum(near, far) - half, np.maximum(near, far) + half]).astype(np.float32)


# Share of its image speed an object keeps from one frame to the next. Traffic that passes and drives away slows down in
# the image because of perspective. Tuned at 25 fps on real tracks whose last detections were hidden.
DAMPING = 0.85
DAMPING_RANGE = (0.8, 0.92)


def travel(steps: int, damping: float) -> float:
    """Distance covered in ``steps`` frames, in units of the current speed: d + d^2 + ... + d^steps."""
    return damping * (1 - damping**steps) / (1 - damping)


def center(box: np.ndarray) -> np.ndarray:
    return (box[:2] + box[2:]) / 2


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    area_a = ((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))[:, None]
    area_b = ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[None, :]
    return inter / (area_a + area_b - inter + 1e-9)


def match_scores(dets: np.ndarray, preds: np.ndarray, iou_threshold: float, max_center_dist: float) -> np.ndarray:
    """Association score per (detection, prediction); 0 means "cannot match".

    IoU is used when it clears ``iou_threshold``. Otherwise a pair can still match if the centres are within
    ``max_center_dist`` box diagonals and the sizes are similar, scored below any IoU match.
    """
    ious = iou_matrix(dets, preds)
    if len(dets) == 0 or len(preds) == 0:
        return ious
    dc = (dets[:, None, :2] + dets[:, None, 2:]) / 2
    pc = (preds[None, :, :2] + preds[None, :, 2:]) / 2
    dist = np.linalg.norm(dc - pc, axis=-1)
    diag = np.linalg.norm(preds[None, :, 2:] - preds[None, :, :2], axis=-1)
    area_d = ((dets[:, 2] - dets[:, 0]) * (dets[:, 3] - dets[:, 1]))[:, None]
    area_p = ((preds[:, 2] - preds[:, 0]) * (preds[:, 3] - preds[:, 1]))[None, :]
    ratio = np.minimum(area_d, area_p) / (np.maximum(area_d, area_p) + 1e-9)
    near = (dist <= max_center_dist * diag) & (ratio >= 0.3)
    dist_score = iou_threshold * 0.99 * (1 - dist / (max_center_dist * diag + 1e-9))
    return np.where(ious >= iou_threshold, ious, np.where(near, dist_score.clip(1e-3), 0.0))


def grow(box: np.ndarray, factor: float) -> np.ndarray:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    hw, hh = (box[2] - box[0]) / 2 * factor, (box[3] - box[1]) / 2 * factor
    return np.array([cx - hw, cy - hh, cx + hw, cy + hh], np.float32)


class TemporalSmoother:
    MAX_GROWTH = 1.3  # cap on the growth of a held box
    # A track seen only twice may link two different objects, and then its speed means nothing. If it seems fast, it is
    # held for this many frames only.
    UNSURE_HOLD = 3
    CENTER_DIST = 1.5  # centre-distance fallback radius, in box diagonals

    def __init__(self, cfg: TemporalConfig, frame_size: tuple[int, int] | None = None):
        self.cfg = cfg
        self.frame_size = frame_size  # (width, height); held boxes leaving the frame are dropped
        self.delay = max(cfg.max_gap, cfg.hold_backward) if cfg.enabled else 0
        self._buffer: deque[_Frame] = deque()
        self._tracks: dict[int, _Track] = {}
        self._next_id = 0
        self._newest = -1
        self._last_emitted = -1
        self.total_tracks = 0
        self.tracks_by_class: dict[int, int] = {}

    # ------------------------------------------------------------------ public API
    def push(self, index: int, payload: Any, detections: Detections | None) -> list[tuple[int, Any, list[Region]]]:
        """Add a frame; ``detections=None`` marks a frame on which detection was skipped.

        Returns the frames that are now final, oldest first, each with the regions to anonymize.
        """
        if index <= self._newest:
            raise ValueError("Frames must be pushed in increasing index order")
        self._newest = index
        frame = _Frame(index, payload)
        self._buffer.append(frame)

        if not self.cfg.enabled:
            dets = detections if detections is not None else Detections.empty()
            regions = [Region(b, int(c), -1, DETECTED, float(s))
                       for b, c, s in zip(dets.xyxy, dets.classes, dets.scores, strict=True)]
            self._buffer.clear()
            return [(index, payload, regions)]

        if detections is not None:
            self._update(frame, detections)

        out = []
        while len(self._buffer) > self.delay:
            out.append(self._emit(self._buffer.popleft()))
        self._prune()
        return out

    def flush(self) -> list[tuple[int, Any, list[Region]]]:
        out = [self._emit(f) for f in self._buffer]
        self._buffer.clear()
        return out

    # ------------------------------------------------------------------ internals
    def _frames_between(self, start: int, stop: int):
        """Buffered frames with ``start <= index < stop``."""
        for f in self._buffer:
            if start <= f.index < stop:
                yield f

    def _update(self, frame: _Frame, dets: Detections) -> None:
        cfg = self.cfg
        index = frame.index
        for cls in np.unique(dets.classes):
            mask = dets.classes == cls
            boxes, scores = dets.xyxy[mask], dets.scores[mask]
            candidates = [t for t in self._tracks.values()
                          if t.cls == cls and t.last < index and index - t.last <= cfg.max_gap]
            matched_dets: set[int] = set()
            if candidates:
                predicted = np.stack([t.predict(index) for t in candidates])
                scores_m = match_scores(boxes, predicted, cfg.iou_threshold, self.CENTER_DIST)
                # Greedy assignment, best score first.
                for flat in np.argsort(-scores_m, axis=None):
                    d, t = np.unravel_index(flat, scores_m.shape)
                    if scores_m[d, t] <= 0:
                        break
                    track = candidates[t]
                    if d in matched_dets or track.last == index:
                        continue
                    matched_dets.add(int(d))
                    self._extend(track, frame, boxes[d], float(scores[d]))
            for d in range(len(boxes)):
                if d not in matched_dets:
                    self._start(int(cls), frame, boxes[d], float(scores[d]))

    def _extend(self, track: _Track, frame: _Frame, box: np.ndarray, score: float) -> None:
        gap = frame.index - track.last
        if gap > 1:
            for f in self._frames_between(track.last + 1, frame.index):
                alpha = (f.index - track.last) / gap
                f.boxes.setdefault(track.id, (track.box * (1 - alpha) + box * alpha, INTERPOLATED, score))
        track.observe(frame.index, box.astype(np.float32), score)
        frame.boxes[track.id] = (track.box, DETECTED, score)

    def _start(self, cls: int, frame: _Frame, box: np.ndarray, score: float) -> None:
        track = _Track(self._next_id, cls, frame.index, frame.index, box.astype(np.float32), score)
        self._next_id += 1
        self._tracks[track.id] = track
        self.total_tracks += 1
        self.tracks_by_class[cls] = self.tracks_by_class.get(cls, 0) + 1
        for f in self._frames_between(frame.index - self.cfg.hold_backward, frame.index):
            f.boxes.setdefault(track.id, (track.box, HELD, score))
        frame.boxes[track.id] = (track.box, DETECTED, score)

    def _emit(self, frame: _Frame) -> tuple[int, Any, list[Region]]:
        cfg = self.cfg
        regions = []
        for tid, (box, source, score) in frame.boxes.items():
            track = self._tracks.get(tid)
            if track is not None and track.hits >= cfg.min_hits:
                regions.append(Region(box, track.cls, tid, source, score))
        for track in self._tracks.values():
            dt = frame.index - track.last
            if track.id in frame.boxes or dt <= 0 or dt > cfg.hold_forward or track.hits < cfg.min_hits:
                continue
            if dt > self.UNSURE_HOLD and track.hits < 3 and self._is_fast(track):
                continue
            box = grow(track.cover(frame.index), min(self.MAX_GROWTH, 1 + cfg.hold_growth * dt))
            if self.frame_size is not None and not self._center_inside(track.predict(frame.index)):
                continue  # the object has left the frame
            regions.append(Region(box, track.cls, track.id, HELD, track.score))
        self._last_emitted = frame.index
        return frame.index, frame.payload, regions

    @staticmethod
    def _is_fast(track: _Track) -> bool:
        """Moves more than a third of its own diagonal per frame."""
        speed = np.linalg.norm(track.velocity)
        diag = np.linalg.norm(track.box[2:] - track.box[:2])
        return speed > diag / 3

    def _center_inside(self, box: np.ndarray) -> bool:
        w, h = self.frame_size
        cx, cy = center(box)
        return 0 <= cx < w and 0 <= cy < h

    def _prune(self) -> None:
        cfg = self.cfg
        dead = [tid for tid, t in self._tracks.items()
                if self._newest - t.last > cfg.max_gap and self._last_emitted >= t.last + cfg.hold_forward]
        for tid in dead:
            del self._tracks[tid]
