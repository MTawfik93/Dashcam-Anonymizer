import numpy as np

from dashcam_anonymizer.config import TemporalConfig
from dashcam_anonymizer.detectors import FACE, PLATE, Detections
from dashcam_anonymizer.temporal import DAMPING_RANGE, DETECTED, HELD, INTERPOLATED, TemporalSmoother, travel


def dets(*boxes, cls=PLATE):
    if not boxes:
        return Detections.empty()
    return Detections(np.array(boxes, np.float32), np.full(len(boxes), 0.9, np.float32),
                      np.full(len(boxes), cls, np.int32))


def run(cfg, script, n):
    sm = TemporalSmoother(cfg)
    out = []
    for i in range(n):
        out += sm.push(i, i, script.get(i, Detections.empty()))
    out += sm.flush()
    return sm, {idx: regions for idx, _, regions in out}


def test_every_frame_is_emitted_once_in_order():
    sm = TemporalSmoother(TemporalConfig(max_gap=5, hold_backward=3))
    emitted = []
    for i in range(20):
        emitted += [idx for idx, _, _ in sm.push(i, f"frame{i}", Detections.empty())]
    emitted += [idx for idx, _, _ in sm.flush()]
    assert emitted == list(range(20))


def test_gap_is_interpolated_linearly():
    cfg = TemporalConfig(max_gap=5, hold_backward=0, hold_forward=0)
    _, out = run(cfg, {2: dets([0, 0, 10, 10]), 6: dets([4, 0, 14, 10])}, 10)
    assert [r.source for r in out[2]] == [DETECTED]
    for i, expected_x in zip(range(3, 6), (1, 2, 3), strict=True):
        (r,) = out[i]
        assert r.source == INTERPOLATED
        np.testing.assert_allclose(r.xyxy, [expected_x, 0, expected_x + 10, 10], atol=1e-5)
    assert out[1] == [] and out[7] == []


def test_gap_longer_than_max_gap_starts_new_track():
    cfg = TemporalConfig(max_gap=2, hold_backward=0, hold_forward=0)
    sm, out = run(cfg, {0: dets([0, 0, 10, 10]), 5: dets([0, 0, 10, 10])}, 8)
    assert sm.total_tracks == 2
    assert all(out[i] == [] for i in (1, 2, 3, 4))


def test_hold_backward_and_forward():
    cfg = TemporalConfig(max_gap=4, hold_backward=2, hold_forward=3, hold_growth=0.0)
    _, out = run(cfg, {5: dets([0, 0, 10, 10])}, 12)
    covered = sorted(i for i, regions in out.items() if regions)
    assert covered == [3, 4, 5, 6, 7, 8]
    assert out[3][0].source == HELD and out[8][0].source == HELD


def test_hold_forward_box_grows():
    cfg = TemporalConfig(max_gap=2, hold_backward=0, hold_forward=2, hold_growth=0.1)
    _, out = run(cfg, {0: dets([0, 0, 10, 10])}, 4)
    w1 = out[1][0].xyxy[2] - out[1][0].xyxy[0]
    w2 = out[2][0].xyxy[2] - out[2][0].xyxy[0]
    assert 10 < w1 < w2


def test_min_hits_filters_single_frame_false_positive():
    cfg = TemporalConfig(max_gap=3, hold_backward=1, hold_forward=1, min_hits=2)
    script = {1: dets([0, 0, 10, 10]), 6: dets([50, 50, 60, 60]), 7: dets([51, 50, 61, 60])}
    _, out = run(cfg, script, 10)
    assert all(not out[i] for i in range(0, 5))  # single-hit track dropped entirely
    assert out[5] and out[6] and out[7]  # two-hit track kept, including its backward hold


def test_classes_do_not_match_each_other():
    cfg = TemporalConfig(max_gap=3, hold_backward=0, hold_forward=0)
    script = {0: dets([0, 0, 10, 10], cls=FACE), 1: dets([0, 0, 10, 10], cls=PLATE)}
    sm, _ = run(cfg, script, 3)
    assert sm.total_tracks == 2


def test_skipped_frames_are_filled_by_interpolation():
    cfg = TemporalConfig(detect_every=3, max_gap=3, hold_backward=0, hold_forward=0)
    sm = TemporalSmoother(cfg)
    out = []
    for i in range(7):
        d = dets([i, 0, i + 10, 10]) if i % 3 == 0 else None
        out += sm.push(i, i, d)
    out += sm.flush()
    assert all(len(regions) == 1 for _, _, regions in out)


def test_disabled_passes_detections_through():
    sm = TemporalSmoother(TemporalConfig(enabled=False))
    (item,) = sm.push(0, "f", dets([0, 0, 5, 5]))
    assert item[0] == 0 and len(item[2]) == 1
    assert sm.flush() == []


def test_small_fast_object_keeps_one_track_via_center_distance():
    # A 12x4 px plate moving 10 px/frame: zero IoU between frames, but one physical object.
    cfg = TemporalConfig(max_gap=3, hold_backward=0, hold_forward=2)
    script = {i: dets([100 + 10 * i, 50, 112 + 10 * i, 54]) for i in range(8)}
    sm, _ = run(cfg, script, 8)
    assert sm.total_tracks == 1


def test_held_box_does_not_drift_or_balloon():
    cfg = TemporalConfig(max_gap=2, hold_backward=0, hold_forward=8, hold_growth=0.2)
    script = {0: dets([0, 0, 10, 10]), 1: dets([4, 0, 14, 10])}  # slow: 4 px/frame, held the full 8 frames
    _, out = run(cfg, script, 10)
    last = out[9][0].xyxy
    slow, fast = (4 * travel(8, d) for d in DAMPING_RANGE)
    assert (last[2] - last[0]) <= (10 + fast - slow) * TemporalSmoother.MAX_GROWTH + 1e-3
    assert (last[3] - last[1]) <= 10 * TemporalSmoother.MAX_GROWTH + 1e-3
    assert 9 + slow <= (last[0] + last[2]) / 2 <= 9 + fast


def test_partial_last_detection_does_not_shrink_the_held_box():
    # Real case: the last detection of a passing car's plate covers only part of it. The box used to shrink to nothing.
    cfg = TemporalConfig(max_gap=2, hold_backward=0, hold_forward=4, hold_growth=0.0)
    script = {0: dets([0, 0, 47, 14]), 1: dets([40, 0, 82, 14]), 2: dets([84, 0, 113, 14])}
    _, out = run(cfg, script, 8)
    for i in range(3, 7):
        (r,) = out[i]
        assert r.source == HELD
        assert r.xyxy[2] - r.xyxy[0] >= 47


def test_held_box_covers_a_passing_car_that_slows_down_in_the_image():
    # Plate centre and width follow perspective: both are proportional to 1 / distance.
    def plate(i):
        near = 1 / (1 + 0.15 * i)
        cx, half = 900 - 500 * near, 36 * near
        return [cx - half, 200 - half / 4, cx + half, 200 + half / 4]

    cfg = TemporalConfig(max_gap=12, hold_backward=0, hold_forward=8)
    _, out = run(cfg, {i: dets(plate(i)) for i in range(6)}, 14)
    for i in range(6, 14):
        (r,), true = out[i], plate(i)
        assert r.xyxy[0] <= true[0] and r.xyxy[2] >= true[2], f"plate visible in frame {i}"


def test_held_box_leaving_frame_is_dropped():
    cfg = TemporalConfig(max_gap=2, hold_backward=0, hold_forward=8, hold_growth=0.0)
    sm = TemporalSmoother(cfg, frame_size=(60, 40))
    out = []
    for i, d in enumerate([dets([15, 10, 25, 20]), dets([35, 10, 45, 20])] + [Detections.empty()] * 6):
        out += sm.push(i, i, d)
    out += sm.flush()
    held_frames = [idx for idx, _, regions in out if regions and regions[0].source == HELD]
    assert held_frames == [2]  # expected centre x=57 is inside; by frame 3 (x=71) the object has left the frame


def test_fast_track_seen_only_twice_is_held_briefly():
    cfg = TemporalConfig(max_gap=2, hold_backward=0, hold_forward=8, hold_growth=0.0)
    script = {0: dets([0, 0, 10, 10]), 1: dets([10, 0, 20, 10])}  # 10 px/frame on a 14 px diagonal
    _, out = run(cfg, script, 12)
    held = sorted(i for i, regions in out.items() if regions and regions[0].source == HELD)
    assert held == [2, 3, 4]  # == UNSURE_HOLD frames, not hold_forward
