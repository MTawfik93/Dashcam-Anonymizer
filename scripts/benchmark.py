"""Throughput benchmark of the full video pipeline (decode -> detect -> track -> blur -> encode).

    python scripts/benchmark.py clip.mp4 --seconds 20 --out results/benchmark.md
"""

from __future__ import annotations

import argparse
import platform
import subprocess
import tempfile
from pathlib import Path

from dashcam_anonymizer import Anonymizer, AnonymizerConfig


def gpu_name() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=10)
        return out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else "none"
    except (OSError, subprocess.TimeoutExpired):
        return "none"


def presets() -> dict[str, AnonymizerConfig]:
    full = AnonymizerConfig()
    fast = AnonymizerConfig()
    fast.temporal.detect_every, fast.faces.input_scale = 2, 0.5
    faster = AnonymizerConfig()
    faster.temporal.detect_every, faster.faces.input_scale = 3, 0.5
    cpu = AnonymizerConfig(device="cpu")
    cpu.temporal.detect_every, cpu.faces.input_scale = 3, 0.5
    return {"full (every frame)": full, "fast (every 2nd)": fast, "faster (every 3rd)": faster,
            "CPU only, every 3rd": cpu}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", type=Path)
    p.add_argument("--seconds", type=float, default=20)
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    rows = ["| Preset | Device | Pipeline FPS | Detector ms / detected frame | Realtime factor |",
            "|---|---|---:|---:|---:|"]
    with tempfile.TemporaryDirectory() as tmp:
        for name, cfg in presets().items():
            cfg.video.max_seconds = args.seconds
            anonymizer = Anonymizer(cfg)
            report = anonymizer.process_video(args.video, Path(tmp) / "out.mp4", progress=False)
            device = "GPU" if "CUDAExecutionProvider" in report.providers.values() else "CPU"
            rows.append(f"| {name} | {device} | {report.processing_fps:.1f} | {report.detector_ms_per_frame:.0f} | "
                        f"{report.processing_fps / report.fps:.2f}x |")
            print(rows[-1])
    header = (f"Input: {report.width}x{report.height} @ {report.fps:g} fps, first {args.seconds:g} s · "
              f"GPU: {gpu_name()} · CPU: {platform.processor() or platform.machine()}")
    text = "\n".join([header, "", *rows])
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
