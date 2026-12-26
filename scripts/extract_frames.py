"""Sample frames from dashcam videos for labeling, with model pre-annotations.

Writes ``images/*.jpg``, YOLO-format ``labels/*.txt`` (class 0 = face, 1 = plate) and ``prelabels.csv`` (every
pre-label with its score). Then *correct* the boxes with ``scripts/review_labels.py`` (add missed ones, delete false
ones) and run ``scripts/evaluate.py``. Pre-labels turn labeling into reviewing, which is several times faster.

Frames are spread evenly over each video with a random offset, independent of what the model finds: picking frames
by detections would hide the model's misses.

Several configs can be given; their detections are merged, so one model's misses are often another's pre-labels:

    python scripts/extract_frames.py D:/dashcam/clips -o datasets/plates --plates-only \\
        -c configs/prelabel.yaml configs/prelabel_large.yaml configs/default.yaml
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import cv2

from dashcam_anonymizer import AnonymizerConfig
from dashcam_anonymizer.detectors import FACE, HEAD, PLATE, Detections, build_detector
from dashcam_anonymizer.video import VIDEO_EXTENSIONS

LABEL_CLASSES = {FACE: 0, HEAD: 0, PLATE: 1}  # head fallback boxes are pre-labels for faces


def sample_indices(count: int, n: int, rng: random.Random) -> list[int]:
    """One random frame from each of ``n`` equal parts of the video."""
    n = min(n, count)
    edges = [i * count // n for i in range(n + 1)] if n else []
    return [rng.randrange(a, b) for a, b in zip(edges, edges[1:], strict=False)]


def merge(parts: list[Detections]) -> Detections:
    """Union of several detectors' boxes. Of two same-class boxes on one object, the higher score is kept."""
    dets = Detections.concat(parts)
    keep: list[int] = []
    for i in dets.scores.argsort()[::-1]:
        x1, y1, x2, y2 = dets.xyxy[i]
        for j in keep:
            a1, b1, a2, b2 = dets.xyxy[j]
            inter = max(0.0, min(x2, a2) - max(x1, a1)) * max(0.0, min(y2, b2) - max(y1, b1))
            smaller = min((x2 - x1) * (y2 - y1), (a2 - a1) * (b2 - b1))
            # Relative to the smaller box, so half a plate cut off by a tile edge counts as a duplicate too.
            if dets.classes[i] == dets.classes[j] and inter > 0.5 * smaller:
                break
        else:
            keep.append(int(i))
    return Detections(dets.xyxy[keep], dets.scores[keep], dets.classes[keep])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", type=Path, help="Video file or folder of videos")
    p.add_argument("-o", "--output", type=Path, default=Path("datasets/eval"))
    p.add_argument("-c", "--config", type=Path, nargs="+", help="Detector settings for the pre-labels")
    p.add_argument("--plates-only", action="store_true", help="No face pre-labels")
    p.add_argument("--per-video", type=int, default=8)
    p.add_argument("--no-prelabel", action="store_true", help="Only extract frames")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    videos = [args.input] if args.input.is_file() else sorted(
        v for v in args.input.iterdir() if v.suffix.lower() in VIDEO_EXTENSIONS)
    images, labels = args.output / "images", args.output / "labels"
    if labels.is_dir() and any(labels.iterdir()):
        p.error(f"{labels} already has labels; choose another output folder so corrections are not overwritten")
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    configs = [AnonymizerConfig.from_yaml(c) for c in args.config] if args.config else [AnonymizerConfig()]
    if args.plates_only:
        for cfg in configs:
            cfg.faces.enabled = cfg.person_heads.enabled = False
    detectors = [] if args.no_prelabel else [build_detector(cfg) for cfg in configs]
    rng = random.Random(args.seed)

    total, rows = 0, []
    for video in videos:
        cap = cv2.VideoCapture(str(video))
        wanted = set(sample_indices(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), args.per_video, rng))
        idx = written = 0
        # Decode from the start: seeking by frame number is unreliable in dashcam .TS files.
        while wanted and cap.grab():
            if idx not in wanted:
                idx += 1
                continue
            wanted.discard(idx)
            ok, frame = cap.retrieve()
            name = f"{video.stem}_f{idx:06d}"
            idx += 1
            if not ok:
                continue
            cv2.imwrite(str(images / f"{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            lines = []
            if detectors:
                h, w = frame.shape[:2]
                dets = merge([d.detect(frame) for d in detectors])
                for (x1, y1, x2, y2), score, cls in zip(dets.xyxy, dets.scores, dets.classes, strict=True):
                    cx, cy, bw, bh = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h
                    lines.append(f"{LABEL_CLASSES[int(cls)]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                    rows.append([name, LABEL_CLASSES[int(cls)], *(round(float(v), 1) for v in (x1, y1, x2, y2)),
                                 round(float(score), 3)])
            (labels / f"{name}.txt").write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
            written += 1
        cap.release()
        total += written
        print(f"{video.name}: {written} frames" + (f", {len(wanted)} could not be read" if wanted else ""), flush=True)
    (args.output / "classes.txt").write_text("face\nplate\n", encoding="utf-8")
    with open(args.output / "prelabels.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["frame", "class", "x1", "y1", "x2", "y2", "score"], *rows])
    print(f"Wrote {total} frames with {len(rows)} pre-labels to {args.output}")


if __name__ == "__main__":
    main()
