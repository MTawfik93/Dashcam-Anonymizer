"""Evaluate anonymization quality on labeled frames (YOLO format: 0 = face, 1 = plate).

For anonymization, the question is not "is the box exactly right" but "is the sensitive pixel area hidden".
Per class we report:

* **coverage recall**: share of ground-truth objects whose area is >= ``--coverage`` covered by anonymized
  regions (any class: a head-fallback ellipse that hides a face counts). This is the headline metric.
* **box recall / precision** at IoU >= ``--iou`` between padded predicted boxes and ground truth.
* **pixel coverage**: share of all ground-truth pixels that end up anonymized.

Plates narrower than ``--min-plate-width`` px are reported separately as "illegible": a plate that a human
cannot read at source cannot leak, so the legible subset is what matters for privacy.

If the dataset has a ``reviewed.txt`` (written by ``scripts/review_labels.py``), only the frames listed there are used:
uncorrected pre-labels come from the models themselves and would make the score look better than it is.

    python scripts/evaluate.py datasets/eval --out results/eval.md
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from dashcam_anonymizer import AnonymizerConfig
from dashcam_anonymizer.detectors import FACE, HEAD, PLATE, build_detector
from dashcam_anonymizer.effects import pad_box
from dashcam_anonymizer.temporal import iou_matrix

PRED_TO_GT = {FACE: 0, HEAD: 0, PLATE: 1}
GT_NAMES = {0: "face", 1: "plate"}


def read_yolo(path: Path, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    boxes, classes = [], []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").split("\n"):
            parts = line.split()
            if len(parts) != 5:
                continue
            c, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
            boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
            classes.append(c)
    return np.array(boxes, np.float32).reshape(-1, 4), np.array(classes, np.int32)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", type=Path, help="Folder with images/ and labels/")
    p.add_argument("-c", "--config", type=Path)
    p.add_argument("--iou", type=float, default=0.3)
    p.add_argument("--coverage", type=float, default=0.8)
    p.add_argument("--min-plate-width", type=int, default=25)
    p.add_argument("--out", type=Path, help="Write a markdown report here")
    args = p.parse_args()

    cfg = AnonymizerConfig.from_yaml(args.config) if args.config else AnonymizerConfig()
    detector = build_detector(cfg)
    padding = {FACE: cfg.faces.padding, HEAD: cfg.person_heads.padding, PLATE: cfg.plates.padding}

    stats: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    images = sorted((args.dataset / "images").glob("*.jpg")) + sorted((args.dataset / "images").glob("*.png"))
    reviewed = args.dataset / "reviewed.txt"
    if reviewed.is_file():
        names = set(reviewed.read_text(encoding="utf-8").split())
        print(f"{len(names)} of {len(images)} frames are reviewed; using only those")
        images = [i for i in images if i.stem in names]
    for img_path in images:
        frame = cv2.imread(str(img_path))
        h, w = frame.shape[:2]
        gt_boxes, gt_cls = read_yolo(args.dataset / "labels" / f"{img_path.stem}.txt", w, h)
        dets = detector.detect(frame)
        mask = np.zeros((h, w), bool)
        padded = []
        for box, cls in zip(dets.xyxy, dets.classes, strict=True):
            pb = pad_box(box, padding[int(cls)], w, h)
            if pb is not None:
                mask[pb[1]:pb[3], pb[0]:pb[2]] = True
                padded.append((np.array(pb, np.float32), PRED_TO_GT[int(cls)]))

        for gt_c in GT_NAMES:
            sel = gt_cls == gt_c
            gts = gt_boxes[sel]
            preds = np.array([b for b, c in padded if c == gt_c], np.float32).reshape(-1, 4)
            ious = iou_matrix(gts, preds)
            for i, g in enumerate(gts):
                x1, y1, x2, y2 = np.clip(g, 0, [w, h, w, h]).astype(int)
                area = max(1, (x2 - x1) * (y2 - y1))
                covered = mask[y1:y2, x1:x2].sum() / area
                legible = gt_c != 1 or (g[2] - g[0]) >= args.min_plate_width
                for key in (GT_NAMES[gt_c], f"{GT_NAMES[gt_c]} ({'legible' if legible else 'illegible'})"):
                    s = stats[key]
                    s["gt"] += 1
                    s["covered"] += covered >= args.coverage
                    s["box_hit"] += bool(len(preds)) and ious[i].max() >= args.iou
                    s["pix_total"] += area
                    s["pix_covered"] += covered * area
            if len(preds):
                matched = (ious.max(axis=0) >= args.iou) if len(gts) else np.zeros(len(preds), bool)
                stats[GT_NAMES[gt_c]]["pred"] += len(preds)
                stats[GT_NAMES[gt_c]]["pred_hit"] += matched.sum()

    rows = ["| Class | GT objects | Coverage recall | Box recall | Box precision | Pixel coverage |",
            "|---|---:|---:|---:|---:|---:|"]
    for key in sorted(stats):
        s = stats[key]
        prec = f"{s['pred_hit'] / s['pred']:.1%}" if s.get("pred") else "-"
        rows.append(f"| {key} | {int(s['gt'])} | {s['covered'] / max(1, s['gt']):.1%} | "
                    f"{s['box_hit'] / max(1, s['gt']):.1%} | {prec} | "
                    f"{s['pix_covered'] / max(1, s['pix_total']):.1%} |")
    report = "\n".join([f"Evaluated {len(images)} frames | IoU >= {args.iou} | coverage >= {args.coverage:.0%} | "
                        f"legible plate >= {args.min_plate_width}px wide", "", *rows])
    print(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
