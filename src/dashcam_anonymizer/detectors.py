"""Frame-level detectors for privacy-sensitive regions.

All detectors return :class:`Detections` in absolute pixel ``xyxy`` coordinates of the input frame:

* faces   - YuNet (OpenCV model zoo, MIT)
* plates  - YOLOv9 end-to-end plate detector from ``open-image-models`` (MIT), with optional SAHI-style tiling
* scene   - RF-DETR COCO detector (Apache-2.0): vehicles guide a second, zoomed-in plate pass; small pedestrians
            get their head region anonymized when the face is too small for YuNet
"""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from .config import AnonymizerConfig, FaceConfig, PersonHeadConfig, PlateConfig, SceneConfig
from .runtime import providers_for, yunet_model_path

LOGGER = logging.getLogger(__name__)

FACE, PLATE, HEAD = 0, 1, 2
CLASS_NAMES = ("face", "plate", "head")


@dataclass
class Detections:
    xyxy: np.ndarray  # (N, 4) float32
    scores: np.ndarray  # (N,) float32
    classes: np.ndarray  # (N,) int32

    @classmethod
    def empty(cls) -> Detections:
        return cls(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int32))

    @classmethod
    def concat(cls, items: list[Detections]) -> Detections:
        items = [d for d in items if len(d)]
        if not items:
            return cls.empty()
        return cls(
            np.concatenate([d.xyxy for d in items]).astype(np.float32),
            np.concatenate([d.scores for d in items]).astype(np.float32),
            np.concatenate([d.classes for d in items]).astype(np.int32),
        )

    def __len__(self) -> int:
        return len(self.scores)


class Detector(Protocol):
    def detect(self, frame: np.ndarray) -> Detections: ...


def _clip(xyxy: np.ndarray, width: int, height: int) -> np.ndarray:
    xyxy = xyxy.copy()
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, width)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, height)
    return xyxy


def nms(xyxy: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Indices kept by greedy non-maximum suppression."""
    if len(scores) == 0:
        return np.zeros(0, np.int64)
    x1, y1, x2, y2 = xyxy.T
    areas = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_threshold]
    return np.array(keep, np.int64)


def make_tiles(width: int, height: int, cols: int, rows: int, overlap: float) -> list[tuple[int, int, int, int]]:
    """Overlapping tiles ``(x1, y1, x2, y2)`` covering the whole frame."""
    tiles = []
    tile_w = width / (cols - (cols - 1) * overlap) if cols > 1 else width
    tile_h = height / (rows - (rows - 1) * overlap) if rows > 1 else height
    for r in range(rows):
        for c in range(cols):
            x1 = round(c * tile_w * (1 - overlap))
            y1 = round(r * tile_h * (1 - overlap))
            x2 = width if c == cols - 1 else round(x1 + tile_w)
            y2 = height if r == rows - 1 else round(y1 + tile_h)
            tiles.append((x1, y1, x2, y2))
    return tiles


class FaceDetector:
    def __init__(self, cfg: FaceConfig):
        self.cfg = cfg
        self.model_path = str(yunet_model_path(cfg.model_path))
        self._net = cv2.FaceDetectorYN.create(
            self.model_path, "", (320, 320), cfg.score_threshold, cfg.nms_threshold, 5000
        )
        self._size: tuple[int, int] | None = None

    def detect(self, frame: np.ndarray) -> Detections:
        scale = self.cfg.input_scale
        image = frame if scale == 1.0 else cv2.resize(frame, None, fx=scale, fy=scale)
        h, w = image.shape[:2]
        if self._size != (w, h):
            self._net.setInputSize((w, h))
            self._size = (w, h)
        _, faces = self._net.detect(image)
        if faces is None or len(faces) == 0:
            return Detections.empty()
        x, y, bw, bh = faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 3]
        xyxy = np.stack([x, y, x + bw, y + bh], axis=1) / scale
        xyxy = _clip(xyxy, frame.shape[1], frame.shape[0])
        return Detections(xyxy.astype(np.float32), faces[:, -1].astype(np.float32),
                          np.full(len(faces), FACE, np.int32))


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]


class _OIMDetector:
    """Model weights and postprocessing from ``open-image-models``, with our own preprocessing and inference call.

    The library's ``predict`` prepares the input in float64, which takes as long as the GPU does, and it turns a
    failed inference into "nothing detected". For anonymization that would show the original frame, so here
    errors are raised.
    """

    def __init__(self, model: str, score_threshold: float, device: str):
        from open_image_models import create_detector
        from open_image_models.detection.core.yolo_v9.inference import YoloV9Detector

        self._det = create_detector(model, conf_thresh=score_threshold, providers=providers_for(device))
        self._session = self._det.model
        self._input = self._session.get_inputs()[0].name
        self._infer = self._yolo if isinstance(self._det, YoloV9Detector) else self._rf_detr
        self.provider = self._session.get_providers()[0]
        LOGGER.info("%s running on %s", model, self.provider)

    def _yolo(self, image: np.ndarray) -> list:
        from open_image_models.detection.core.yolo_v9.postprocess import convert_to_detection_result
        from open_image_models.detection.core.yolo_v9.preprocess import letterbox

        boxed, ratio, padding = letterbox(image, self._det.img_size)
        blob = cv2.dnn.blobFromImage(boxed, 1 / 255, swapRB=True)
        predictions = self._session.run(None, {self._input: blob})[0]
        return convert_to_detection_result(predictions, self._det.class_labels, ratio, padding,
                                           self._det.conf_thresh)

    def _rf_detr(self, image: np.ndarray) -> list:
        from open_image_models.detection.core.rf_detr.postprocess import convert_to_detection_result

        height, width = self._det.img_size
        resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
        blob = (cv2.dnn.blobFromImage(resized, 1 / 255, swapRB=True) - IMAGENET_MEAN) / IMAGENET_STD
        boxes, logits = self._session.run(None, {self._input: blob})[:2]
        return convert_to_detection_result(boxes, logits, self._det.class_labels, image.shape[:2],
                                           self._det.conf_thresh, self._det.num_select)

    def predict(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[str]]:
        results = self._infer(image)
        if not results:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), []
        xyxy = np.array([r.bounding_box.xyxy for r in results], np.float32)
        scores = np.array([r.confidence for r in results], np.float32)
        return xyxy, scores, [r.label for r in results]


VEHICLE_LABELS = frozenset({"car", "truck", "bus", "motorcycle"})


@dataclass
class SceneObjects:
    """COCO objects of interest in one frame."""

    vehicles: np.ndarray  # (N, 4)
    persons: np.ndarray  # (M, 4)
    person_scores: np.ndarray  # (M,)

    @classmethod
    def empty(cls) -> SceneObjects:
        z = np.zeros((0, 4), np.float32)
        return cls(z, z.copy(), np.zeros(0, np.float32))


class SceneDetector:
    """RF-DETR COCO detector; finds vehicles (to guide plate search) and pedestrians (head fallback)."""

    def __init__(self, cfg: SceneConfig, device: str = "auto"):
        self.cfg = cfg
        self._det = _OIMDetector(cfg.model, cfg.score_threshold, device)
        self.provider = self._det.provider

    def detect_objects(self, frame: np.ndarray) -> SceneObjects:
        xyxy, scores, labels = self._det.predict(frame)
        if not len(scores):
            return SceneObjects.empty()
        return self.split(xyxy, scores, np.array(labels), frame.shape[1], self.cfg.ego_max_width)

    @staticmethod
    def split(xyxy: np.ndarray, scores: np.ndarray, labels: np.ndarray, width: int,
              ego_max_width: float) -> SceneObjects:
        vehicles = np.isin(labels, list(VEHICLE_LABELS))
        # The camera's own hood / bumper often shows up as a frame-wide "car" at the bottom edge.
        vehicles &= (xyxy[:, 2] - xyxy[:, 0]) <= ego_max_width * width
        v_boxes, v_scores = xyxy[vehicles], scores[vehicles]
        # COCO detectors often emit car + truck for the same vehicle.
        v_boxes = v_boxes[nms(v_boxes, v_scores, 0.6)]
        persons = labels == "person"
        return SceneObjects(v_boxes, xyxy[persons], scores[persons])


def plausible_plates(boxes: np.ndarray, vehicle: tuple[int, int, int, int]) -> np.ndarray:
    """Mask of plate boxes (crop coordinates) consistent with a plate on the given vehicle crop."""
    if not len(boxes):
        return np.zeros(0, bool)
    vw, vh = vehicle[2] - vehicle[0], vehicle[3] - vehicle[1]
    w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    aspect = w / np.maximum(h, 1e-6)
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    return (aspect >= 1.2) & (aspect <= 8.0) & (w <= 0.6 * vw) & (cy >= 0.3 * vh)


class PlateDetector:
    def __init__(self, cfg: PlateConfig, device: str = "auto"):
        self.cfg = cfg
        # The ONNX model filters at the lowest threshold we use; per-region thresholds are applied after.
        low = min(cfg.score_threshold, cfg.vehicle_score_threshold if cfg.vehicle_guided else 1.0)
        self._det = _OIMDetector(cfg.model, low, device)
        self.provider = self._det.provider

    def vehicle_regions(self, vehicles: np.ndarray, width: int, height: int) -> list[tuple[int, int, int, int]]:
        """Crops around the largest vehicles, padded so plates on the bumper edge stay inside."""
        if not len(vehicles):
            return []
        sizes = np.minimum(vehicles[:, 2] - vehicles[:, 0], vehicles[:, 3] - vehicles[:, 1])
        order = np.argsort(-sizes)
        regions = []
        for i in order[: self.cfg.max_vehicle_crops]:
            if sizes[i] < self.cfg.min_vehicle_px:
                break
            x1, y1, x2, y2 = vehicles[i]
            mx, my = (x2 - x1) * 0.1, (y2 - y1) * 0.1
            regions.append((max(0, int(x1 - mx)), max(0, int(y1 - my)),
                            min(width, int(x2 + mx)), min(height, int(y2 + my))))
        return regions

    def _predict(self, frame: np.ndarray, region: tuple[int, int, int, int], threshold: float,
                 vehicle: bool) -> tuple[np.ndarray, np.ndarray]:
        x1, y1, x2, y2 = region
        boxes, scores, _ = self._det.predict(np.ascontiguousarray(frame[y1:y2, x1:x2]))
        keep = scores >= threshold
        if vehicle:
            keep &= plausible_plates(boxes, region)
        return boxes[keep] + np.array([x1, y1, x1, y1], np.float32), scores[keep]

    def detect(self, frame: np.ndarray, vehicles: np.ndarray | None = None) -> Detections:
        h, w = frame.shape[:2]
        cfg = self.cfg
        boxes, scores = [], []
        for tile in make_tiles(w, h, *cfg.tiles, cfg.tile_overlap):
            b, s = self._predict(frame, tile, cfg.score_threshold, vehicle=False)
            boxes.append(b)
            scores.append(s)
        if vehicles is not None and cfg.vehicle_guided:
            found = np.concatenate(boxes)
            centers = np.stack([(found[:, 0] + found[:, 2]) / 2, (found[:, 1] + found[:, 3]) / 2], axis=1)
            for region in self.vehicle_regions(vehicles, w, h):
                x1, y1, x2, y2 = region
                inside = (centers[:, 0] >= x1) & (centers[:, 0] <= x2) & (centers[:, 1] >= y1) & (centers[:, 1] <= y2)
                if inside.any():  # the full-frame pass already found this vehicle's plate
                    continue
                b, s = self._predict(frame, region, cfg.vehicle_score_threshold, vehicle=True)
                boxes.append(b)
                scores.append(s)
        xyxy, conf = np.concatenate(boxes), np.concatenate(scores)
        if not len(conf):
            return Detections.empty()
        keep = nms(xyxy, conf, 0.3)
        return Detections(_clip(xyxy[keep], w, h), conf[keep], np.full(len(keep), PLATE, np.int32))


def heads_from_persons(persons: np.ndarray, scores: np.ndarray, cfg: PersonHeadConfig,
                       shape: tuple[int, ...]) -> Detections:
    """Head regions (top ``head_fraction`` of the box) of persons shorter than ``max_person_height``."""
    if not len(persons):
        return Detections.empty()
    heights = persons[:, 3] - persons[:, 1]
    keep = (heights <= cfg.max_person_height) & (scores >= cfg.score_threshold)
    persons, scores = persons[keep], scores[keep]
    if not len(persons):
        return Detections.empty()
    x1, y1, x2, y2 = persons.T
    head_h = (y2 - y1) * cfg.head_fraction
    cx = (x1 + x2) / 2
    half_w = np.maximum((x2 - x1) * 0.3, head_h * 0.5)
    heads = np.stack([cx - half_w, y1, cx + half_w, y1 + head_h], axis=1)
    heads = _clip(heads, shape[1], shape[0])
    return Detections(heads.astype(np.float32), scores.astype(np.float32), np.full(len(heads), HEAD, np.int32))


class CompositeDetector:
    """Runs the enabled stages on a frame and merges their outputs.

    Stage order: scene (COCO, optional) -> faces -> plates (tiles + vehicle crops) -> pedestrian heads.
    """

    def __init__(self, cfg: AnonymizerConfig):
        self.cfg = cfg
        self.faces = FaceDetector(cfg.faces) if cfg.faces.enabled else None
        self.plates = PlateDetector(cfg.plates, cfg.device) if cfg.plates.enabled else None
        self.scene = SceneDetector(cfg.scene, cfg.device) if cfg.needs_scene else None
        if not (self.faces or self.plates or cfg.person_heads.enabled):
            raise ValueError("At least one of faces / plates / person_heads must be enabled")
        # YuNet runs on the CPU (OpenCV DNN) while the ONNX stages use the GPU; both release the GIL, so the
        # face pass overlaps with scene + plates instead of adding to them.
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="faces") if self.faces else None
        # The models keep per-call state (YuNet's input size), so callers in different threads take turns.
        self._lock = threading.Lock()

    def detect(self, frame: np.ndarray) -> Detections:
        with self._lock:
            return self._detect(frame)

    def detect_quick(self, frame: np.ndarray) -> Detections:
        """Plates only, without the vehicle crops: cheap enough to run on every frame of a live stream.

        It misses distant plates, faces and pedestrians, but finds the large plates of passing cars, which may
        be visible for only one or two frames.
        """
        with self._lock:
            return self.plates.detect(frame) if self.plates else Detections.empty()

    def _detect(self, frame: np.ndarray) -> Detections:
        faces = self._pool.submit(self.faces.detect, frame) if self._pool else None
        objects = self.scene.detect_objects(frame) if self.scene else SceneObjects.empty()
        parts = []
        if self.plates:
            parts.append(self.plates.detect(frame, objects.vehicles if self.scene else None))
        if self.cfg.person_heads.enabled:
            parts.append(heads_from_persons(objects.persons, objects.person_scores, self.cfg.person_heads,
                                            frame.shape))
        if faces is not None:
            parts.append(faces.result())
        return Detections.concat(parts)

    @property
    def providers(self) -> dict[str, str]:
        out = {}
        if self.faces:
            out["faces"] = "OpenCV-CPU"
        if self.plates:
            out["plates"] = self.plates.provider
        if self.scene:
            out["scene"] = self.scene.provider
        return out


def build_detector(cfg: AnonymizerConfig) -> CompositeDetector:
    return CompositeDetector(cfg)
