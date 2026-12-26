import json
import shutil
import subprocess

import cv2
import numpy as np
import pytest

from dashcam_anonymizer import cli
from dashcam_anonymizer.config import AnonymizerConfig
from dashcam_anonymizer.pipeline import Anonymizer
from dashcam_anonymizer.video import VideoReader

from .conftest import ScriptedDetector

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def make_video(path, n=30, size=(320, 240), fps=15, audio=False):
    w, h = size
    rng = np.random.default_rng(1)
    # Blocky texture: survives lossy encoding, but has edges that a blur clearly destroys.
    coarse = rng.integers(0, 256, (h // 8, w // 8, 3), dtype=np.uint8)
    base = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_NEAREST)
    tmp = path.with_name("raw.avi")
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    for _ in range(n):
        writer.write(base)
    writer.release()
    if not audio:
        tmp.replace(path)
        return base
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-f", "lavfi", "-i",
                    f"sine=frequency=440:duration={n / fps}", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", str(path)], check=True)
    return base


def test_process_image_blurs_detected_region(textured_frame):
    det = ScriptedDetector({0: [(100, 60, 180, 140)]})
    out, regions = Anonymizer(AnonymizerConfig(), detector=det).process_image(textured_frame)
    assert len(regions) == 1
    assert out[90:110, 130:150].std() < textured_frame[90:110, 130:150].std() * 0.5
    assert np.array_equal(out[:40], textured_frame[:40])


@needs_ffmpeg
def test_video_roundtrip_fills_missed_frames_and_keeps_audio(tmp_path):
    src, dst = tmp_path / "in.mp4", tmp_path / "out.mp4"
    base = make_video(src, n=20, audio=True)
    box = (100, 60, 180, 140)
    # Detected on frames 0..19 except a 3-frame miss at 8-10.
    script = {i: [box] for i in range(20) if i not in (8, 9, 10)}
    cfg = AnonymizerConfig()
    cfg.effect.mode = "solid"
    cfg.plates.padding = 0.0
    report = Anonymizer(cfg, detector=ScriptedDetector(script)).process_video(src, dst, progress=False)

    assert report.frames == 20
    assert report.regions_by_source.get("interpolated") == 3
    assert "audio" in report.output_streams
    with VideoReader(dst) as reader:
        frames = list(reader)
    assert len(frames) == 20
    for f in frames:  # every frame, including the missed ones, is covered
        assert f[90:110, 130:150].std() < 8
        assert np.abs(f[:40].astype(int) - base[:40].astype(int)).mean() < 25  # rest roughly intact


@needs_ffmpeg
def test_cli_folder_batch_with_report(tmp_path, monkeypatch):
    in_dir = tmp_path / "clips"
    in_dir.mkdir()
    make_video(in_dir / "a.avi", n=6)
    cv2.imwrite(str(in_dir / "b.jpg"), np.zeros((64, 64, 3), np.uint8))

    monkeypatch.setattr("dashcam_anonymizer.pipeline.build_detector", lambda cfg: ScriptedDetector({}))
    rc = cli.main([str(in_dir), "-o", str(tmp_path / "out"), "--report", "-q"])
    assert rc == 0
    assert (tmp_path / "out" / "a.mp4").is_file()
    assert (tmp_path / "out" / "b.jpg").is_file()
    report = json.loads((tmp_path / "out" / "a.json").read_text())
    assert report["frames"] == 6


def test_cli_rejects_missing_input(tmp_path, capsys):
    assert cli.main([str(tmp_path / "missing.mp4")]) == 2


@needs_ffmpeg
def test_side_by_side_doubles_width(tmp_path):
    src, dst = tmp_path / "in.avi", tmp_path / "out.mp4"
    make_video(src, n=5)
    Anonymizer(AnonymizerConfig(), detector=ScriptedDetector({})).process_video(src, dst, side_by_side=True,
                                                                                progress=False)
    with VideoReader(dst) as reader:
        assert (reader.info.width, reader.info.height) == (640, 240)


@needs_ffmpeg
def test_detect_every_skips_detector_calls_but_covers_all_frames(tmp_path):
    src, dst = tmp_path / "in.avi", tmp_path / "out.mp4"
    make_video(src, n=12)
    box = (100, 60, 180, 140)
    det = ScriptedDetector({i: [box] for i in range(12)})
    cfg = AnonymizerConfig()
    cfg.temporal.detect_every = 3
    report = Anonymizer(cfg, detector=det).process_video(src, dst, progress=False)
    assert det.calls == 4  # frames 0, 3, 6, 9
    assert report.regions_by_source["detected"] == 4
    assert sum(report.regions_by_source.values()) == 12  # every frame covered
