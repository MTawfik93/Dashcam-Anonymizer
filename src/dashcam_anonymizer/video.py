"""Video reading and writing.

Frames are piped as raw BGR into FFmpeg (H.264, single encode). Afterwards the audio track and, where the
container allows it, dashcam GPS/subtitle/data streams and metadata are remuxed from the source file without
re-encoding. Without FFmpeg on PATH, OpenCV's writer is used as a video-only fallback.
"""

from __future__ import annotations

import contextlib
import logging
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import VideoConfig

LOGGER = logging.getLogger(__name__)

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".ts", ".m4v", ".mts", ".wmv", ".webm"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def ffmpeg_path() -> str | None:
    return shutil.which("ffmpeg")


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    frame_count: int

    @property
    def duration(self) -> float:
        return self.frame_count / self.fps if self.fps else 0.0


class VideoReader:
    def __init__(self, path: str | Path, max_seconds: float | None = None):
        self.path = Path(path)
        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            raise OSError(f"Cannot open video: {self.path}")
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        fps = fps if fps and fps > 0 and fps < 1000 else 30.0
        count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.max_frames = int(max_seconds * fps) if max_seconds else None
        if self.max_frames is not None and count:
            count = min(count, self.max_frames)
        self.info = VideoInfo(
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), fps, count
        )

    def __iter__(self) -> Iterator[np.ndarray]:
        n = 0
        while self.max_frames is None or n < self.max_frames:
            frame = self.read()
            if frame is None:
                break
            n += 1
            yield frame

    def read(self) -> np.ndarray | None:
        """Next frame, or ``None`` at the end of the clip."""
        ok, frame = self._cap.read()
        return frame if ok else None

    def skip(self) -> bool:
        """Move past one frame without converting it; ``False`` at the end of the clip."""
        return self._cap.grab()

    def close(self) -> None:
        self._cap.release()

    def __enter__(self) -> VideoReader:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class VideoWriter:
    """Writes BGR frames; on ``close()`` remuxes audio/data streams from ``source`` when possible."""

    def __init__(self, path: str | Path, info: VideoInfo, cfg: VideoConfig, source: str | Path | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.info, self.cfg, self.source = info, cfg, Path(source) if source else None
        self.ffmpeg = ffmpeg_path()
        self.remuxed_streams: list[str] = []
        self._tmpdir = tempfile.TemporaryDirectory(prefix="anonymizer-")
        self._video_only = Path(self._tmpdir.name) / f"video{self.path.suffix or '.mp4'}"
        self._log = open(Path(self._tmpdir.name) / "ffmpeg.log", "wb")  # noqa: SIM115 - closed in close()
        w, h = info.width, info.height
        if self.ffmpeg:
            cmd = [
                self.ffmpeg, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{info.fps:.6f}", "-i", "-",
                "-c:v", cfg.codec, "-pix_fmt", "yuv420p",
            ]
            cmd += ["-cq", str(cfg.crf)] if "nvenc" in cfg.codec else ["-crf", str(cfg.crf), "-preset", cfg.preset]
            cmd.append(str(self._video_only))
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=self._log)
            self._cv_writer = None
        else:
            LOGGER.warning("ffmpeg not found on PATH: writing video-only output with OpenCV (no audio/GPS).")
            self._proc = None
            self._cv_writer = cv2.VideoWriter(str(self._video_only), cv2.VideoWriter_fourcc(*"mp4v"),
                                              info.fps, (w, h))

    def write(self, frame: np.ndarray) -> None:
        if self._proc is not None:
            try:
                self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())
            except BrokenPipeError as exc:
                raise RuntimeError(f"ffmpeg encoder failed:\n{self._read_log()}") from exc
        else:
            self._cv_writer.write(frame)

    def _read_log(self) -> str:
        self._log.flush()
        return (Path(self._tmpdir.name) / "ffmpeg.log").read_text(errors="replace")

    def close(self) -> Path:
        try:
            if self._proc is not None:
                self._proc.stdin.close()
                if self._proc.wait() != 0:
                    raise RuntimeError(f"ffmpeg encoder failed:\n{self._read_log()}")
            else:
                self._cv_writer.release()
            self._finalize()
        finally:
            self._log.close()
            self._tmpdir.cleanup()
        return self.path

    def _finalize(self) -> None:
        if self.ffmpeg and self.source and self.cfg.copy_audio:
            attempts = []
            if self.cfg.copy_data_streams:
                attempts.append(["-map", "1:a?", "-map", "1:s?", "-map", "1:d?", "-copy_unknown"])
            attempts.append(["-map", "1:a?"])
            for extra in attempts:
                cmd = [self.ffmpeg, "-y", "-loglevel", "error", "-i", str(self._video_only), "-i", str(self.source),
                       "-map", "0:v:0", *extra, "-c", "copy", "-map_metadata", "1"]
                if self.path.suffix.lower() in {".mp4", ".mov", ".m4v"}:
                    cmd += ["-movflags", "+faststart"]
                if subprocess.run([*cmd, str(self.path)], capture_output=True).returncode == 0:
                    self.remuxed_streams = probe_stream_types(self.path)
                    return
            LOGGER.warning("Could not remux audio/data streams from %s; writing video only.", self.source)
        shutil.move(str(self._video_only), self.path)

    def __enter__(self) -> VideoWriter:
        return self

    def __exit__(self, *exc) -> None:
        if exc[0] is None:
            self.close()
        else:  # don't mask the original error with an encoder error
            with contextlib.suppress(Exception):
                self.close()


def probe_stream_types(path: str | Path) -> list[str]:
    """Codec types of all streams in ``path`` (e.g. ``['video', 'audio', 'subtitle']``), via ffprobe."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return []
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]
