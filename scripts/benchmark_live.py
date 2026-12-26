"""Live mode on one clip: does it keep up, and what does it miss compared with the full-quality pipeline?

    python scripts/benchmark_live.py clip.TS --start 20 --seconds 12

The clip is played in real time and then analysed offline with a detection on every frame. "Covered" is the share
of full-quality detections whose centre and at least 80% of whose area are hidden in the same live frame. The
reference is the same models at full quality, not hand-made labels.
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from dashcam_anonymizer import Anonymizer, AnonymizerConfig, FolderSource, LiveSession
from dashcam_anonymizer.detectors import CLASS_NAMES
from dashcam_anonymizer.live import live_preset
from dashcam_anonymizer.video import VideoReader


class RecordingSession(LiveSession):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.regions, self.samples = {}, []

    def _show(self, items):
        for item in items:
            super()._show([item])
            self.regions[item[1].source_index] = [(r.cls, r.xyxy) for r in item[2]]


def covered(box: np.ndarray, others: list[np.ndarray], padding: float = 0.15) -> bool:
    x1, y1, x2, y2 = box
    for o in others:
        px, py = (o[2] - o[0]) * padding, (o[3] - o[1]) * padding
        w = min(x2, o[2] + px) - max(x1, o[0] - px)
        h = min(y2, o[3] + py) - max(y1, o[1] - py)
        if w > 0 and h > 0 and w * h >= 0.8 * (x2 - x1) * (y2 - y1):
            return True
    return False


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", type=Path)
    p.add_argument("--start", type=float, default=0)
    p.add_argument("--seconds", type=float, default=12)
    p.add_argument("--no-reference", action="store_true", help="Only measure speed")
    p.add_argument("--show-misses", action="store_true", help="List the uncovered plates that are >= 20 px wide")
    args = p.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "clip.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(args.start), "-i", str(args.video), "-t",
                        str(args.seconds), "-an", "-c:v", "libx264", "-crf", "14", "-preset", "veryfast", str(clip)],
                       check=True)
        anonymizer = Anonymizer(live_preset(AnonymizerConfig()))
        session = RecordingSession(anonymizer, FolderSource(tmp), idle_timeout=None).start()
        while session.running:
            time.sleep(0.5)
            if session.stats.state == "playing":
                session.samples.append(session.snapshot())
        s = session.stats
        steady = session.samples[len(session.samples) // 4:-2]
        print(f"state {s.state} {s.error} | {s.frames} frames shown, {s.dropped} dropped | "
              f"source {s.source_fps:g} fps, shown {np.median([x.display_fps for x in steady]):.1f} fps | "
              f"{100 * s.checked / max(1, s.frames):.0f}% of frames checked | latency {session._latency:.2f} s")
        if args.no_reference:
            return
        detector = Anonymizer(AnonymizerConfig()).detector
        hits, total = defaultdict(int), defaultdict(int)
        with VideoReader(clip) as reader:
            for i, frame in enumerate(reader):
                if i not in session.regions:  # dropped, so never shown
                    continue
                dets = detector.detect(frame)
                live = [b for _, b in session.regions[i]]
                for box, cls in zip(dets.xyxy, dets.classes, strict=True):
                    name = CLASS_NAMES[cls]
                    if name == "plate":
                        name = f"plate {'>= 20' if box[2] - box[0] >= 20 else '< 20'} px wide"
                    total[name] += 1
                    hits[name] += (ok := covered(box, live))
                    if args.show_misses and not ok and ">=" in name:
                        print("missed: frame", i, box.round().tolist())
        for name in sorted(total):
            print(f"{name}: {hits[name]}/{total[name]} full-quality detections covered live "
                  f"({100 * hits[name] / total[name]:.1f}%)")


if __name__ == "__main__":
    main()
