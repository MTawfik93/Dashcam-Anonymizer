import threading
import time

import cv2
import numpy as np
import pytest

from dashcam_anonymizer.config import AnonymizerConfig
from dashcam_anonymizer.detectors import PLATE, Detections
from dashcam_anonymizer.live import FolderSource, LiveSession, _Rate, camera_of, list_clips
from dashcam_anonymizer.pipeline import Anonymizer

from .conftest import ScriptedDetector
from .test_pipeline import make_video

BOX = (100, 60, 180, 140)


class SlowDetector(ScriptedDetector):
    def __init__(self, delay, fail_at=None):
        super().__init__({i: [BOX] for i in range(10_000)})
        self.delay, self.fail_at = delay, fail_at

    def detect(self, frame):
        time.sleep(self.delay)
        if self.fail_at is not None and self.calls >= self.fail_at:
            raise RuntimeError("detector died")
        return super().detect(frame)


class TwoSpeedDetector(SlowDetector):
    """A slow full pass and a fast quick pass; both see the object only in bright frames."""

    def __init__(self, full_delay, quick_delay):
        super().__init__(full_delay)
        self.quick_delay = quick_delay

    def _look(self, frame, delay):
        time.sleep(delay)
        if frame[120, 140].mean() < 200:
            return Detections.empty()
        return Detections(np.array([BOX], np.float32), np.array([0.9], np.float32), np.array([PLATE], np.int32))

    def detect(self, frame):
        return self._look(frame, self.delay)

    def detect_quick(self, frame):
        return self._look(frame, self.quick_delay)


class RecordingSession(LiveSession):
    """Remembers the regions of every published frame."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, idle_timeout=None, **kwargs)
        self.shown = []

    def _show(self, items):
        for item in items:
            super()._show([item])
            self.shown.append((item[0], [r.source for r in item[2]]))


def session_for(folder, detector, **source):
    return RecordingSession(Anonymizer(AnonymizerConfig(), detector=detector), FolderSource(folder, **source))


def wait_until(condition, timeout=15):
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.02)


def test_camera_and_clip_listing(tmp_path):
    for name in ("b_CH2_2.TS", "a_CH1_1.TS", "c_ch1_3.ts", "notes.txt"):
        (tmp_path / name).touch()
    assert [p.name for p in list_clips(tmp_path)] == ["a_CH1_1.TS", "b_CH2_2.TS", "c_ch1_3.ts"]
    assert [p.name for p in list_clips(tmp_path, "CH1")] == ["a_CH1_1.TS", "c_ch1_3.ts"]
    assert camera_of(tmp_path / "drive.mp4") is None
    with pytest.raises(NotADirectoryError):
        list_clips(tmp_path / "missing")


def test_start_at_skips_earlier_clips(tmp_path):
    for name in ("1.mp4", "2.mp4", "3.mp4"):
        (tmp_path / name).touch()
    clips = FolderSource(tmp_path, start_at="2.mp4").clips(threading.Event())
    assert [p.name for p in clips] == ["2.mp4", "3.mp4"]


def test_plays_all_clips_in_real_time_with_every_frame_covered(tmp_path):
    make_video(tmp_path / "1.avi", n=20, fps=25)
    make_video(tmp_path / "2.avi", n=20, fps=25)
    s = session_for(tmp_path, SlowDetector(0.09))
    start = time.monotonic()
    s.start()
    wait_until(lambda: not s.running)
    assert s.stats.state == "finished"
    assert s.stats.frames + s.stats.dropped == 40
    assert time.monotonic() - start >= 1.5  # 1.6 s of video is not rushed through
    # The object is visible in every frame but detected in only some: all shown frames must hide it.
    assert all(len(sources) == 1 for _, sources in s.shown)
    assert {"detected", "interpolated"} <= {src for _, sources in s.shown for src in sources}
    # Clip boundary: the last frame of a clip is always analysed.
    assert s.shown[-1][1] == ["detected"]


def test_slow_detector_drops_frames_but_never_widens_the_detection_gap(tmp_path):
    make_video(tmp_path / "1.avi", n=75, fps=25)
    s = session_for(tmp_path, SlowDetector(0.4))
    s.start()
    wait_until(lambda: not s.running)
    assert s.stats.dropped > 0
    detected = [i for i, sources in s.shown if sources == ["detected"]]
    assert max(np.diff(detected)) <= s.max_detect_gap
    assert all(sources for _, sources in s.shown)


def test_object_visible_in_a_single_frame_is_caught(tmp_path):
    writer = cv2.VideoWriter(str(tmp_path / "1.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 25, (320, 240))
    for i in range(40):
        writer.write(np.full((240, 320, 3), 255 if i == 13 else 0, np.uint8))
    writer.release()
    s = session_for(tmp_path, TwoSpeedDetector(0.09, 0.01))
    s.start()
    wait_until(lambda: not s.running)
    assert s.stats.frames == 40
    assert s.shown[13][1] == ["detected"]


def test_unchecked_frames_are_dropped_not_shown(tmp_path):
    make_video(tmp_path / "1.avi", n=75, fps=25)
    s = session_for(tmp_path, TwoSpeedDetector(0.1, 0.06))  # cannot keep up with 25 fps
    s.start()
    wait_until(lambda: not s.running)
    assert s.stats.dropped > 0
    assert s.stats.checked == s.stats.frames == 75 - s.stats.dropped


def test_detector_failure_stops_the_stream(tmp_path):
    make_video(tmp_path / "1.avi", n=50, fps=25)
    s = session_for(tmp_path, SlowDetector(0.0, fail_at=5))
    s.start()
    wait_until(lambda: not s.running)
    assert s.stats.state == "error"
    assert "detector died" in s.stats.error
    assert s.stats.frames < 50


def test_follow_plays_clips_that_arrive_later(tmp_path):
    s = session_for(tmp_path, SlowDetector(0.0), follow=True).start()
    time.sleep(0.2)
    assert s.running and s.stats.frames == 0
    make_video(tmp_path / "new.mkv.tmp.avi", n=5, fps=25)
    wait_until(lambda: s.stats.frames == 5)
    assert s.running
    s.stop()
    assert not s.running and s.stats.state == "stopped"


def test_stops_without_viewers_and_frames_generator_ends(tmp_path):
    make_video(tmp_path / "1.avi", n=100, fps=25)
    anonymizer = Anonymizer(AnonymizerConfig(), detector=SlowDetector(0.0))
    s = LiveSession(anonymizer, FolderSource(tmp_path), idle_timeout=0.3).start()
    wait_until(lambda: not s.running)
    assert s.stats.state == "stopped" and s.stats.frames < 100

    s = LiveSession(anonymizer, FolderSource(tmp_path), idle_timeout=2).start()
    frames = s.frames()
    assert next(frames)[:2] == b"\xff\xd8"  # JPEG
    s.stop()
    assert len(list(frames)) <= 2


def test_live_requires_temporal_smoothing(tmp_path):
    cfg = AnonymizerConfig()
    cfg.temporal.enabled = False
    with pytest.raises(ValueError, match="temporal"):
        LiveSession(Anonymizer(cfg, detector=ScriptedDetector({})), FolderSource(tmp_path))


def test_rate_survives_two_frames_at_the_same_clock_reading(monkeypatch):
    monkeypatch.setattr("dashcam_anonymizer.live.time.perf_counter", lambda: 5.0)
    rate = _Rate()
    rate.tick()
    rate.tick()
    assert rate.value() == 0.0
