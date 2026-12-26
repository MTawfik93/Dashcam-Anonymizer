"""Command line interface: ``dashcam-anonymize INPUT [-o OUTPUT] [options]``."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import EFFECT_MODES, AnonymizerConfig
from .video import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dashcam-anonymize",
        description="Blur faces and license plates in dashcam videos and images.",
    )
    p.add_argument("input", type=Path, help="Video, image, or a folder of them")
    p.add_argument("-o", "--output", type=Path, help="Output file (single input) or folder (folder input)")
    p.add_argument("-c", "--config", type=Path, help="YAML config overriding the defaults")
    p.add_argument("--mode", choices=EFFECT_MODES, help="Anonymization effect")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), help="Inference device")
    p.add_argument("--no-faces", action="store_true", help="Disable face detection")
    p.add_argument("--no-plates", action="store_true", help="Disable license plate detection")
    p.add_argument("--no-heads", action="store_true", help="Disable the distant-pedestrian head fallback")
    p.add_argument("--detect-every", type=int, metavar="N", help="Run detectors every N frames, interpolate rest")
    p.add_argument("--fast", action="store_true", help="Preset: detect every 2nd frame, faces at 0.5 scale")
    p.add_argument("--plate-tiles", type=int, nargs=2, metavar=("COLS", "ROWS"), help="Plate detector tiling")
    p.add_argument("--no-temporal", action="store_true", help="Disable tracking/interpolation (per-frame only)")
    p.add_argument("--max-seconds", type=float, help="Only process the first N seconds of each video")
    p.add_argument("--debug", action="store_true", help="Draw detection boxes (detected=thick, filled-in=thin, *)")
    p.add_argument("--side-by-side", action="store_true", help="Write original | anonymized side by side")
    p.add_argument("--report", action="store_true", help="Write a JSON report next to each output video")
    p.add_argument("--recursive", action="store_true", help="Search input folder recursively")
    p.add_argument("-q", "--quiet", action="store_true", help="No progress bars")
    p.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
    return p


def config_from_args(args: argparse.Namespace) -> AnonymizerConfig:
    cfg = AnonymizerConfig.from_yaml(args.config) if args.config else AnonymizerConfig()
    if args.mode:
        cfg.effect.mode = args.mode
    if args.device:
        cfg.device = args.device
    if args.no_faces:
        cfg.faces.enabled = False
    if args.no_plates:
        cfg.plates.enabled = False
    if args.no_heads:
        cfg.person_heads.enabled = False
    if args.fast:
        cfg.temporal.detect_every = 2
        cfg.faces.input_scale = 0.5
    if args.detect_every:
        cfg.temporal.detect_every = args.detect_every
        cfg.temporal.max_gap = max(cfg.temporal.max_gap, args.detect_every)
    if args.plate_tiles:
        cfg.plates.tiles = tuple(args.plate_tiles)
    if args.no_temporal:
        cfg.temporal.enabled = False
    if args.max_seconds:
        cfg.video.max_seconds = args.max_seconds
    return cfg.validate()


def collect_inputs(path: Path, recursive: bool) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(path)
    pattern = "**/*" if recursive else "*"
    exts = VIDEO_EXTENSIONS | IMAGE_EXTENSIONS
    return sorted(p for p in path.glob(pattern) if p.is_file() and p.suffix.lower() in exts)


def output_for(src: Path, args: argparse.Namespace, root: Path) -> Path:
    is_video = src.suffix.lower() in VIDEO_EXTENSIONS
    suffix = ".mp4" if is_video else src.suffix
    if root.is_file():
        if args.output:
            return args.output
        return src.with_name(f"{src.stem}_anonymized{suffix}")
    out_root = args.output or root.with_name(f"{root.name}_anonymized")
    return out_root / src.relative_to(root).with_suffix(suffix)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s")
    try:
        cfg = config_from_args(args)
        inputs = collect_inputs(args.input, args.recursive)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not inputs:
        print(f"error: no videos or images found in {args.input}", file=sys.stderr)
        return 2

    from .pipeline import Anonymizer  # heavy imports after argument validation

    anonymizer = Anonymizer(cfg)
    logging.info("Providers: %s", anonymizer.detector.providers)
    for src in inputs:
        dst = output_for(src, args, args.input)
        if src.suffix.lower() in IMAGE_EXTENSIONS:
            regions = anonymizer.process_image_file(src, dst, debug=args.debug)
            logging.info("%s -> %s (%d regions)", src, dst, len(regions))
            continue
        report = anonymizer.process_video(src, dst, debug=args.debug, side_by_side=args.side_by_side,
                                          progress=not args.quiet)
        logging.info(
            "%s -> %s | %d frames at %.1f fps | regions %s | streams %s",
            src, dst, report.frames, report.processing_fps, report.regions_by_class, report.output_streams,
        )
        if args.report:
            report.save(dst.with_suffix(".json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
