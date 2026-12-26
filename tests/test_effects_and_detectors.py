from types import SimpleNamespace

import numpy as np
import pytest

from dashcam_anonymizer.config import AnonymizerConfig, EffectConfig, PersonHeadConfig, PlateConfig
from dashcam_anonymizer.detectors import (
    HEAD,
    PlateDetector,
    SceneDetector,
    _OIMDetector,
    heads_from_persons,
    make_tiles,
    nms,
    plausible_plates,
)
from dashcam_anonymizer.effects import apply_effect, pad_box


@pytest.mark.parametrize("mode", ["blur", "pixelate", "solid"])
@pytest.mark.parametrize("shape", ["rect", "ellipse"])
def test_effect_changes_only_the_box(textured_frame, mode, shape):
    frame = textured_frame.copy()
    box = (100, 60, 180, 140)
    apply_effect(frame, box, EffectConfig(mode=mode), shape)
    x1, y1, x2, y2 = box
    outside = np.ones(frame.shape[:2], bool)
    outside[y1:y2, x1:x2] = False
    assert np.array_equal(frame[outside], textured_frame[outside])
    center = (slice(y1 + 30, y2 - 30), slice(x1 + 30, x2 - 30))
    # The centre must be heavily altered: high-frequency texture destroyed.
    assert frame[center].std() < textured_frame[center].std() * 0.5


def test_pad_box_clips_and_rejects_empty():
    assert pad_box(np.array([-5, -5, 10, 10]), 0.0, 100, 100) == (0, 0, 10, 10)
    assert pad_box(np.array([0, 0, 10, 10]), 0.5, 100, 100) == (0, 0, 15, 15)
    assert pad_box(np.array([50, 50, 51, 51]), 0.0, 100, 100) is None


def test_tiles_cover_frame_with_overlap():
    tiles = make_tiles(1920, 1080, 2, 1, 0.15)
    assert tiles[0][0] == 0 and tiles[-1][2] == 1920
    assert tiles[0][2] > tiles[1][0]  # overlap
    assert all(t[1] == 0 and t[3] == 1080 for t in tiles)
    assert make_tiles(640, 480, 1, 1, 0.2) == [(0, 0, 640, 480)]


def test_nms_suppresses_duplicates_from_overlapping_tiles():
    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 60]], np.float32)
    keep = nms(boxes, np.array([0.9, 0.8, 0.7], np.float32), 0.45)
    assert sorted(keep.tolist()) == [0, 2]


def test_head_region_is_top_of_small_person_only():
    persons = np.array([[100, 100, 140, 200], [300, 0, 400, 470]], np.float32)
    cfg = PersonHeadConfig(head_fraction=0.2, max_person_height=260)
    heads = heads_from_persons(persons, np.array([0.8, 0.9], np.float32), cfg, (480, 640, 3))
    assert len(heads) == 1  # the tall (close) person is left to the face detector
    (x1, y1, x2, y2) = heads.xyxy[0]
    assert y1 == 100 and y2 == pytest.approx(120)
    assert 100 <= x1 < x2 <= 140
    assert heads.classes[0] == HEAD


def test_vehicle_regions_are_padded_sorted_and_filtered():
    det = PlateDetector.__new__(PlateDetector)  # no model needed for region logic
    det.cfg = PlateConfig(min_vehicle_px=20, max_vehicle_crops=2)
    vehicles = np.array([[0, 0, 10, 10], [100, 100, 200, 180], [300, 300, 340, 330], [10, 10, 60, 50]], np.float32)
    regions = det.vehicle_regions(vehicles, 640, 480)
    # Largest first (min side 80, then 40); the 30 px car exceeds max_vehicle_crops, the 10 px one is too small.
    assert regions == [(90, 92, 210, 188), (5, 6, 65, 54)]


def test_config_yaml_overrides(tmp_path):
    path = tmp_path / "cfg.yaml"
    path.write_text("effect:\n  mode: pixelate\nplates:\n  tiles: [3, 2]\n", encoding="utf-8")
    cfg = AnonymizerConfig.from_yaml(path)
    assert cfg.effect.mode == "pixelate" and cfg.plates.tiles == (3, 2)
    assert cfg.faces.enabled  # untouched defaults survive


@pytest.mark.parametrize("bad", [{"effect": {"mode": "nope"}}, {"unknown": 1},
                                 {"temporal": {"detect_every": 5, "max_gap": 2}}])
def test_config_rejects_invalid(bad):
    with pytest.raises(ValueError):
        AnonymizerConfig.from_dict(bad)


def test_scene_split_drops_ego_hood_and_duplicate_vehicle_labels():
    xyxy = np.array([[0, 700, 1920, 1080], [800, 500, 900, 580], [802, 501, 899, 579], [100, 400, 130, 480]],
                    np.float32)
    scores = np.array([0.9, 0.8, 0.6, 0.7], np.float32)
    labels = np.array(["car", "car", "truck", "person"])
    objs = SceneDetector.split(xyxy, scores, labels, 1920, ego_max_width=0.6)
    assert objs.vehicles.tolist() == [[800, 500, 900, 580]]
    assert len(objs.persons) == 1


def test_plausible_plates_geometry_prior():
    vehicle = (0, 0, 200, 160)
    boxes = np.array([
        [80, 120, 120, 132],  # plate-like, lower half -> keep
        [80, 10, 120, 22],  # on the roof -> drop
        [80, 100, 100, 140],  # tall, not plate-shaped -> drop
        [0, 120, 190, 135],  # as wide as the car -> drop
    ], np.float32)
    assert plausible_plates(boxes, vehicle).tolist() == [True, False, False, False]


def test_shipped_default_yaml_matches_code_defaults():
    from pathlib import Path

    path = Path(__file__).parent.parent / "configs" / "default.yaml"
    assert AnonymizerConfig.from_yaml(path).to_dict() == AnonymizerConfig().to_dict()


def test_failed_inference_raises_instead_of_reporting_nothing():
    class Broken:
        def run(self, *args):
            raise RuntimeError("out of GPU memory")

    det = object.__new__(_OIMDetector)
    det._session, det._input, det._det = Broken(), "images", SimpleNamespace(img_size=(64, 64))
    for infer in (det._yolo, det._rf_detr):
        det._infer = infer
        with pytest.raises(RuntimeError, match="out of GPU memory"):
            det.predict(np.zeros((48, 80, 3), np.uint8))
