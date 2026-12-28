"""Real-time anonymization: play a folder of clips as a live stream.

The offline pipeline runs decode, detection and encoding one after another. That is simple, but slower than
playback. Here they overlap, and detection is split in two:

* the **producer** thread decodes frames at playback speed and hands them to the detector,
* the **detector** thread runs a quick plate search on every frame, because the plate of a passing car may
  be visible for only one or two frames, and the full pass (also faces, pedestrians and distant plates) whenever
  it has caught up,
* the **presenter** thread feeds frames, in order, through the same :class:`TemporalSmoother` as the offline
  pipeline, then blurs them and publishes each one a fixed latency after it was decoded.

When the machine cannot keep up, source frames are dropped. Three things never happen: showing a frame that was not
searched for plates, showing a frame before the detections around it are known, and letting more than
``max_detect_gap`` frames pass without a full detection. If a detector fails, the stream stops instead of showing
unprotected frames.
"""

from __future__ import annotations

import logging
import queue
import re
import threading
import time
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import AnonymizerConfig
from .pipeline import Anonymizer
from .temporal import Region, TemporalSmoother
from .video import VIDEO_EXTENSIONS, VideoInfo, VideoReader

LOGGER = logging.getLogger(__name__)

_CAMERA = re.compile(r"CH(\d+)", re.IGNORECASE)


def camera_of(path: Path) -> str | None:
    """Channel of a multi-camera dashcam file name (``..._221010CH1_0001.TS`` -> ``CH1``), if it has one."""
    match = _CAMERA.search(path.stem)
    return f"CH{match.group(1)}" if match else None


def list_clips(folder: str | Path, camera: str | None = None) -> list[Path]:
    """Videos directly inside ``folder`` sorted by name, which is recording order for dashcams."""
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(f"Folder not found: {folder}")
    clips = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
    return [p for p in clips if camera is None or camera_of(p) == camera]


def live_preset(cfg: AnonymizerConfig) -> AnonymizerConfig:
    """Trade some reach for speed: only larger faces, and a closer look at the two largest vehicles.

    The vehicle crops are what catches dim plates offline. With fewer of them, a lower threshold makes up for it;
    the price is an occasional blurred patch that is not a plate.
    """
    cfg.plates.score_threshold = min(cfg.plates.score_threshold, 0.1)
    cfg.faces.input_scale = min(cfg.faces.input_scale, 0.5)
    cfg.plates.max_vehicle_crops = min(cfg.plates.max_vehicle_crops, 2)
    return cfg


class FolderSource:
    """Iterates over the clips of a folder; with ``follow``, keeps waiting for new ones."""

    POLL_S = 1.0
    SETTLED_S = 10.0

    def __init__(self, folder: str | Path, camera: str | None = None, start_at: str | None = None,
                 follow: bool = False):
        self.folder, self.camera, self.start_at, self.follow = Path(folder), camera, start_at, follow

    def _ready(self, path: Path, sizes: dict[Path, int]) -> bool:
        """False while the recorder may still be writing ``path``."""
        stat = path.stat()
        if time.time() - stat.st_mtime > self.SETTLED_S:
            return True
        previous, sizes[path] = sizes.get(path), stat.st_size
        return stat.st_size > 0 and previous == stat.st_size

    def clips(self, stop: threading.Event) -> Iterator[Path]:
        played: set[Path] = set()
        sizes: dict[Path, int] = {}
        while not stop.is_set():
            pending = [p for p in list_clips(self.folder, self.camera)
                       if p not in played and (self.start_at is None or p.name >= self.start_at)]
            if not self.follow:
                yield from pending
                return
            if pending and self._ready(pending[0], sizes):
                played.add(pending[0])
                yield pending[0]
            else:
                stop.wait(self.POLL_S)


@dataclass
class LiveStats:
    state: str = "starting"  # starting | playing | waiting for new clips | finished | stopped | error
    clip: str = ""
    source_fps: float = 0.0
    display_fps: float = 0.0
    checked_fps: float = 0.0  # frames per second that went through a detector, quick or full
    latency_s: float = 0.0
    frames: int = 0
    checked: int = 0
    dropped: int = 0
    regions: int = 0
    clips_played: int = 0
    error: str = ""


@dataclass
class Shot:
    """One decoded frame on its way through the pipeline."""

    frame: np.ndarray
    time: float  # wall-clock time at which a real camera would have captured it
    source_index: int  # frame number in the clip; the smoother counts only frames that are kept


class _Rate:
    """Events per second over a sliding window."""

    def __init__(self, window: float = 3.0):
        self.window = window
        self._times: deque[float] = deque()

    def tick(self) -> None:
        self._times.append(time.perf_counter())

    def value(self) -> float:
        now = time.perf_counter()
        times = [t for t in list(self._times) if now - t <= self.window]
        while self._times and now - self._times[0] > self.window:
            self._times.popleft()
        span = times[-1] - times[0] if times else 0.0
        return (len(times) - 1) / span if span > 0 else 0.0


class _Stopped(Exception):
    pass


class LiveSession:
    """Plays a :class:`FolderSource` in real time and exposes anonymized JPEG frames.

    ``frames()`` yields the newest frame, so a slow viewer skips frames instead of building up delay. The session
    stops itself when nobody has watched for ``idle_timeout`` seconds (``None`` = keep running).
    """

    MAX_LAG_S = 0.25  # drop source frames once decoding is this far behind the clock
    SLACK_S = 0.25  # head start on top of the smoother's delay; grows if the machine needs more
    MAX_LATENCY_S = 4.0
    CATCH_UP_S = 0.002  # per frame
    QUEUE_FRAMES = 48
    MAX_BACKLOG = 4  # frames waiting for the detector before new ones are dropped

    def __init__(self, anonymizer: Anonymizer, source: FolderSource, width: int = 1280, debug: bool = False,
                 jpeg_quality: int = 80, idle_timeout: float | None = 15.0):
        cfg = anonymizer.cfg
        if not cfg.temporal.enabled:
            raise ValueError("Live mode needs temporal.enabled: frames between detections are interpolated")
        self.anonymizer, self.source = anonymizer, source
        self.width, self.debug, self.jpeg_quality, self.idle_timeout = width, debug, jpeg_quality, idle_timeout
        self._quick = getattr(anonymizer.detector, "detect_quick", None) if cfg.plates.enabled else None
        # Half of max_gap, so one missed detection between two hits is still bridged by interpolation.
        self.max_detect_gap = max(1, cfg.temporal.max_gap // 2)
        self.stats = LiveStats()
        self._stop = threading.Event()
        self._queue: queue.Queue[tuple] = queue.Queue(self.QUEUE_FRAMES)
        self._new_frame = threading.Condition()
        self._jpeg: bytes | None = None
        self._seq = 0
        self._latency = self._min_latency = 0.0
        self._display_rate, self._detect_rate = _Rate(), _Rate()
        self._last_viewed = time.perf_counter()
        self._threads = [threading.Thread(target=self._guard, args=(fn,), name=f"live-{name}", daemon=True)
                         for name, fn in (("producer", self._produce), ("presenter", self._present))]

    # ------------------------------------------------------------------ public API
    def start(self) -> LiveSession:
        self._last_viewed = time.perf_counter()
        for t in self._threads:
            t.start()
        return self

    def stop(self) -> None:
        """Stop playback and wait for the threads, so the detector is free for the next session."""
        self._stop.set()
        self._wake()
        for t in self._threads:
            if t.is_alive() and t is not threading.current_thread():
                t.join(timeout=10)
        if self.stats.state not in ("finished", "error"):
            self.stats.state = "stopped"

    @property
    def running(self) -> bool:
        return any(t.is_alive() for t in self._threads)

    def snapshot(self) -> LiveStats:
        s = LiveStats(**vars(self.stats))
        s.display_fps = round(self._display_rate.value(), 1)
        s.checked_fps = round(self._detect_rate.value(), 1)
        s.latency_s = round(self._latency, 2)
        return s

    def frames(self) -> Iterator[bytes]:
        """JPEG frames until the session ends. The last one is repeated every second while nothing is new."""
        seen = 0
        while True:
            self._last_viewed = time.perf_counter()
            with self._new_frame:
                self._new_frame.wait_for(lambda last=seen: self._seq != last or not self.running, timeout=1.0)
                jpeg, changed, seen = self._jpeg, self._seq != seen, self._seq
            if jpeg is not None:
                yield jpeg
            if not changed and not self.running:
                return

    # ------------------------------------------------------------------ threads
    def _guard(self, fn) -> None:
        try:
            fn()
        except _Stopped:
            if self.stats.state not in ("finished", "error"):
                self.stats.state = "stopped"
        except Exception as exc:  # fail closed: stop the stream rather than show unprotected frames
            LOGGER.exception("Live stream failed")
            self.stats.state, self.stats.error = "error", f"{type(exc).__name__}: {exc}"
            self._stop.set()
        finally:
            self._wake()

    def _wake(self) -> None:
        with self._new_frame:
            self._new_frame.notify_all()

    def _check(self) -> None:
        if self.idle_timeout is not None and time.perf_counter() - self._last_viewed > self.idle_timeout:
            LOGGER.info("No viewer for %.0f s, stopping the live stream", self.idle_timeout)
            self._stop.set()
        if self._stop.is_set():
            raise _Stopped

    def _put(self, item: tuple) -> None:
        while True:
            self._check()
            try:
                return self._queue.put(item, timeout=0.5)
            except queue.Full:
                continue

    def _result(self, future: Future):
        while True:
            try:
                return future.result(timeout=0.5)
            except FutureTimeout:
                self._check()

    def _detect(self, frame: np.ndarray, full: bool):
        dets = self.anonymizer.detector.detect(frame) if full else self._quick(frame)
        self._detect_rate.tick()
        return dets

    def _clips(self) -> Iterator[Path]:
        clips = self.source.clips(self._stop)
        while True:
            if self.source.follow and self.stats.clips_played:
                self.stats.state = "waiting for new clips"
            try:
                yield next(clips)
            except StopIteration:
                return

    def _produce(self) -> None:
        with ThreadPoolExecutor(1, thread_name_prefix="live-detector") as pool:
            clock = 0.0
            for path in self._clips():
                self._check()
                try:
                    reader = VideoReader(path)
                except OSError as exc:
                    LOGGER.warning("Skipping unreadable clip: %s", exc)
                    continue
                with reader:
                    if not self.stats.clips_played:  # the first inference is slow; do it before the clock starts
                        size = (reader.info.height, reader.info.width, 3)
                        self._result(pool.submit(self.anonymizer.detector.detect, np.zeros(size, np.uint8)))
                    clock = self._play(reader, pool, max(clock, time.perf_counter()))
                self.stats.clips_played += 1
        self._put(("done",))

    def _play(self, reader: VideoReader, pool: ThreadPoolExecutor, clock: float) -> float:
        """Decode one clip against the wall clock. Returns the time at which the next clip should start."""
        interval = 1 / reader.info.fps
        self._put(("clip", reader.path.name, reader.info))
        backlog: deque[Future] = deque()
        index = source_index = since_full = 0
        frame = reader.read()
        while frame is not None:
            self._check()
            now = time.perf_counter()
            if clock > now:
                self._stop.wait(clock - now)
            shown_at = clock
            clock += interval
            skipped = 0
            while time.perf_counter() - clock > self.MAX_LAG_S and reader.skip():
                clock += interval
                skipped += 1
            self.stats.dropped += skipped
            # Looking one frame ahead lets the final frame always be analysed: nothing after it could reveal
            # an object that appeared since the previous full detection.
            following = reader.read()
            while backlog and backlog[0].done():
                backlog.popleft()
            must = index == 0 or following is None or since_full >= self.max_detect_gap
            future = None
            if must or not backlog:
                while backlog:
                    self._result(backlog.popleft())
                future = pool.submit(self._detect, frame, True)
                since_full = 0
            elif self._quick:
                if len(backlog) >= self.MAX_BACKLOG:  # no time to check this frame, so don't show it
                    self.stats.dropped += 1
                    source_index += 1 + skipped
                    frame = following
                    continue
                future = pool.submit(self._detect, frame, False)
            if future is not None:
                backlog.append(future)
                self.stats.checked += 1
            since_full += 1
            self._put(("frame", index, Shot(frame, shown_at, source_index), future))
            index += 1
            source_index += 1 + skipped
            frame = following
        self._put(("end",))
        return clock

    def _present(self) -> None:
        smoother: TemporalSmoother | None = None
        while True:
            try:
                kind, *data = self._queue.get(timeout=0.5)
            except queue.Empty:
                self._check()
                continue
            if kind == "frame":
                index, shot, future = data
                dets = self._result(future) if future is not None else None
                self._show(smoother.push(index, shot, dets))
            elif kind == "clip":
                name, info = data
                self._begin(name, info)
                smoother = TemporalSmoother(self.anonymizer.cfg.temporal, frame_size=(info.width, info.height))
            elif kind == "end":
                self._show(smoother.flush())
            else:
                self.stats.state = "finished"
                return

    def _begin(self, name: str, info: VideoInfo) -> None:
        self.stats.state, self.stats.clip, self.stats.source_fps = "playing", name, round(info.fps, 2)
        t = self.anonymizer.cfg.temporal
        self._min_latency = max(t.max_gap, t.hold_backward) / info.fps + self.SLACK_S
        self._latency = max(self._latency, self._min_latency)

    def _show(self, items: list[tuple[int, Shot, list[Region]]]) -> None:
        for _, shot, regions in items:
            self._check()
            out = self.anonymizer.render(shot.frame, regions, self.debug)
            if out.shape[1] > self.width:
                height = round(out.shape[0] * self.width / out.shape[1])
                out = cv2.resize(out, (self.width, height), interpolation=cv2.INTER_AREA)
            ok, jpeg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
            if not ok:
                raise RuntimeError("JPEG encoding failed")
            wait = shot.time + self._latency - time.perf_counter()
            if wait > 0:
                self._stop.wait(wait)
                # Win the delay back slowly after a busy spell; unnoticeable in the picture.
                self._latency = max(self._min_latency, self._latency - self.CATCH_UP_S)
            else:  # too slow for the current latency: a slightly longer delay plays smoothly again
                self._latency = min(self.MAX_LATENCY_S, self._latency - wait)
            self._check()
            with self._new_frame:
                self._jpeg = jpeg.tobytes()
                self._seq += 1
                self._new_frame.notify_all()
            self._display_rate.tick()
            self.stats.frames += 1
            self.stats.regions += len(regions)
