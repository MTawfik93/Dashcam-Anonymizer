"""Web app: anonymize uploaded dashcam clips and photos, or play a folder of clips as an anonymized live stream.

Run locally with ``./start_app.sh`` or ``python app.py``; the same file works as a Hugging Face Space entry point.

Environment variables:
    ANONYMIZER_MAX_SECONDS  only process the first N seconds of each upload (default: whole clip; 20 on a Space)
    ANONYMIZER_OUTPUT_DIR   where results are saved (default: outputs/web)
    ANONYMIZER_LIVE_DIR     folder the Live tab starts with (default: ./data or ../data if it exists)
    ANONYMIZER_LIVE_ROOT    if set, the Live tab can only open this folder and its subfolders. Required for the
                            Live tab to appear when the app is reachable from other machines.
"""

from __future__ import annotations

import atexit
import os
import secrets
import sys
import threading
import time
from functools import lru_cache
from pathlib import Path

import cv2
import gradio as gr
from starlette.responses import Response, StreamingResponse
from starlette.routing import Route

HERE = Path(__file__).resolve().parent
try:
    from dashcam_anonymizer import Anonymizer, AnonymizerConfig
except ImportError:  # running from a checkout / HF Space without `pip install .`
    sys.path.insert(0, str(HERE / "src"))
    from dashcam_anonymizer import Anonymizer, AnonymizerConfig
from dashcam_anonymizer.detectors import build_detector  # noqa: E402
from dashcam_anonymizer.live import FolderSource, LiveSession, camera_of, list_clips, live_preset  # noqa: E402
from dashcam_anonymizer.video import VIDEO_EXTENSIONS, VideoReader  # noqa: E402

ON_SPACE = "SPACE_ID" in os.environ
# Hosted demos run on shared CPUs, so clips are cut short there. 0 = whole clip.
MAX_SECONDS = float(os.environ.get("ANONYMIZER_MAX_SECONDS", "20" if ON_SPACE else "0"))
OUTPUT_DIR = Path(os.environ.get("ANONYMIZER_OUTPUT_DIR", HERE / "outputs" / "web"))
LIVE_ROOT = os.environ.get("ANONYMIZER_LIVE_ROOT", "")
LOCAL_ONLY = not ON_SPACE and os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1") in ("127.0.0.1", "localhost", "::1")
LIVE_ENABLED = LOCAL_ONLY or bool(LIVE_ROOT)
ALL_CAMERAS, FIRST_CLIP = "All", "First clip"


@lru_cache(maxsize=4)
def get_detector(faces: bool, plates: bool, heads: bool, speed: str):
    return build_detector(make_config("blur", faces, plates, heads, speed))


def make_config(mode: str, faces: bool, plates: bool, heads: bool, speed: str) -> AnonymizerConfig:
    if not (faces or plates or heads):
        raise gr.Error("Enable at least one of faces, plates or pedestrian heads.")
    cfg = AnonymizerConfig()
    cfg.effect.mode = mode
    cfg.faces.enabled = faces
    cfg.plates.enabled = plates
    cfg.person_heads.enabled = heads
    if speed == "live":
        live_preset(cfg)
    elif speed == "fast":
        cfg.temporal.detect_every = 2
        cfg.faces.input_scale = 0.5
    return cfg


def get_anonymizer(mode: str, faces: bool, plates: bool, heads: bool, speed: str) -> Anonymizer:
    cfg = make_config(mode, faces, plates, heads, speed)
    return Anonymizer(cfg, detector=get_detector(faces, plates, heads, speed))


# ---------------------------------------------------------------------------------------------- upload
def describe_uploads(files) -> str:
    """Name, resolution and length of each upload, so a wrong or broken file is obvious before processing."""
    if not files:
        return ""
    lines = []
    for f in files:
        try:
            with VideoReader(f) as reader:
                i = reader.info
            lines.append(f"- **{Path(f).name}**: {i.width}×{i.height}, {i.fps:g} fps, {i.duration:.0f} s")
        except OSError:
            lines.append(f"- **{Path(f).name}**: cannot be read as a video, it will be skipped")
    return "\n".join(lines)


def run_videos(files, mode, faces, plates, heads, fast, debug, side_by_side, seconds,
               progress=gr.Progress()):  # noqa: B008
    if not files:
        raise gr.Error("Upload at least one video first.")
    anonymizer = get_anonymizer(mode, faces, plates, heads, "fast" if fast else "full")
    limits = [s for s in (seconds, MAX_SECONDS) if s]
    anonymizer.cfg.video.max_seconds = min(limits) if limits else None
    out_dir = OUTPUT_DIR / time.strftime("%Y%m%d-%H%M%S")
    results: list[str] = []
    summaries: dict[str, dict] = {}
    used: set[str] = set()
    for n, src in enumerate(files, 1):
        name = stem = Path(src).stem
        suffix = Path(src).suffix
        k = 1
        while name in used:  # e.g. a.mp4 and a.TS uploaded together
            k += 1
            name = f"{stem}_{k}"
        used.add(name)
        label = name + suffix
        out = out_dir / f"{name}_anonymized.mp4"
        try:
            report = anonymizer.process_video(
                src, out, debug=debug, side_by_side=side_by_side, progress=False,
                on_progress=lambda done, total, n=n: progress(
                    done / total if total else 0, desc=f"clip {n}/{len(files)}, frame {done}/{total}"),
            )
        except OSError as exc:
            summaries[label] = {"error": str(exc)}
            continue
        results.append(str(out))
        summaries[label] = {
            "saved_to": str(out),
            "frames": report.frames,
            "seconds_processed": report.duration_s,
            "processing_fps": report.processing_fps,
            "regions_by_class": report.regions_by_class,
            "regions_by_source": report.regions_by_source,
            "unique_tracks": report.tracks_by_class,
            "providers": report.providers,
            "output_streams": report.output_streams,
        }
        yield results[-1], results, summaries  # show each clip as soon as it is ready
    if not results:
        raise gr.Error("None of the uploaded files could be read as a video.")


def run_image(image, mode, faces, plates, heads, debug):
    if image is None:
        raise gr.Error("Upload an image first.")
    anonymizer = get_anonymizer(mode, faces, plates, heads, "full")
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    out, regions = anonymizer.process_image(bgr, debug=debug)
    counts: dict[str, int] = {}
    for r in regions:
        name = ("face", "plate", "head")[r.cls]
        counts[name] = counts.get(name, 0) + 1
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB), counts


# ---------------------------------------------------------------------------------------------- live
class LivePlayer:
    """The app's single live stream. Starting a new one replaces the old one."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.session: LiveSession | None = None
        self.token = ""

    def start(self, session: LiveSession) -> str:
        with self._lock:
            if self.session:
                self.session.stop()
            self.session, self.token = session.start(), secrets.token_urlsafe(16)
            return self.token

    def stop(self) -> None:
        with self._lock:
            if self.session:
                self.session.stop()

    def find(self, token: str) -> LiveSession | None:
        return self.session if self.token and secrets.compare_digest(token, self.token) else None


PLAYER = LivePlayer()
atexit.register(PLAYER.stop)


def mjpeg(request) -> Response:
    """Multipart JPEG stream, which browsers play natively in an <img> tag."""
    session = PLAYER.find(request.path_params["token"])
    if session is None:
        return Response("No such stream", status_code=404)

    def parts():
        yield b"--frame\r\n"
        for jpeg in session.frames():
            yield b"Content-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpeg) + jpeg + b"\r\n--frame\r\n"

    return StreamingResponse(parts(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


ROUTES = [Route("/live-stream/{token}", mjpeg)]


def default_live_dir() -> str:
    candidates = [os.environ.get("ANONYMIZER_LIVE_DIR"), LIVE_ROOT, HERE / "data", HERE.parent / "data"]
    return next((str(Path(c)) for c in candidates if c and Path(c).is_dir()), "")


def resolve_folder(folder: str) -> Path:
    path = Path(folder.strip().strip('"')).expanduser() if folder and folder.strip() else None
    if path is None:
        raise gr.Error("Enter a folder first.")
    path = path.resolve()
    if LIVE_ROOT and not path.is_relative_to(Path(LIVE_ROOT).resolve()):
        raise gr.Error(f"Only folders inside {LIVE_ROOT} can be opened.")
    if not path.is_dir():
        raise gr.Error(f"Folder not found: {path}")
    return path


def scan_folder(folder: str):
    clips = list_clips(resolve_folder(folder))
    cameras = sorted({c for c in map(camera_of, clips) if c})
    # Two cameras in one folder alternate file by file, so play one of them by default.
    camera = cameras[0] if len(cameras) > 1 else ALL_CAMERAS
    names = clip_names(folder, camera)
    text = f"{len(clips)} clips found" + (f", cameras: {', '.join(cameras)}" if cameras else "")
    return (gr.Radio(choices=[ALL_CAMERAS, *cameras], value=camera),
            gr.Dropdown(choices=[FIRST_CLIP, *names], value=FIRST_CLIP), text)


def clip_names(folder: str, camera: str) -> list[str]:
    return [p.name for p in list_clips(resolve_folder(folder), None if camera == ALL_CAMERAS else camera)]


def update_clips(folder: str, camera: str):
    return gr.Dropdown(choices=[FIRST_CLIP, *clip_names(folder, camera)], value=FIRST_CLIP)


def start_live(folder, camera, first, follow, mode, faces, plates, heads, debug):
    path = resolve_folder(folder)
    if not follow and not clip_names(folder, camera):
        raise gr.Error("No videos found in this folder. Tick 'Wait for new clips' to start before they arrive.")
    anonymizer = get_anonymizer(mode, faces, plates, heads, "live")
    source = FolderSource(path, None if camera == ALL_CAMERAS else camera,
                          None if first in (None, FIRST_CLIP) else first, follow)
    token = PLAYER.start(LiveSession(anonymizer, source, debug=debug))
    return f'<img src="/live-stream/{token}" alt="Anonymized live stream" style="width:100%">', live_status()


def stop_live():
    PLAYER.stop()
    return live_status()


def live_status() -> str:
    if PLAYER.session is None:
        return "Not playing"
    s = PLAYER.session.snapshot()
    if s.state == "error":
        return f"**Stopped because of an error:** {s.error}"
    text = f"**{s.state.capitalize()}**"
    if s.clip:
        text += f" · {s.clip}"
    if s.state == "playing":
        text += (f"  \n{s.display_fps:g} of {s.source_fps:g} fps shown · {s.checked_fps:g} checked per second · "
                 f"{s.latency_s:g} s behind the source")
    return text + f"  \n{s.frames} frames shown, {s.dropped} dropped"


# ---------------------------------------------------------------------------------------------- layout
def build() -> gr.Blocks:
    limit = f" This demo processes the first **{MAX_SECONDS:g} s** of each clip." if MAX_SECONDS else ""
    with gr.Blocks(title="Dashcam Anonymizer") as demo:
        gr.Markdown(
            "# Dashcam Anonymizer\n"
            "Blur **faces** and **license plates** in dashcam footage before you share it. A tracker fills the "
            f"frames the detectors miss.{limit}"
        )
        with gr.Row():
            mode = gr.Radio(["blur", "pixelate", "solid"], value="blur", label="Effect")
            faces = gr.Checkbox(True, label="Faces")
            plates = gr.Checkbox(True, label="License plates")
            heads = gr.Checkbox(True, label="Distant pedestrian heads")
            debug = gr.Checkbox(False, label="Show detection boxes")
        with gr.Tab("Upload video"):
            with gr.Row():
                with gr.Column():
                    videos_in = gr.File(label="Drop one or more clips here (.TS, .MP4, .MOV, .AVI, .MKV, ...)",
                                        file_count="multiple", file_types=sorted(VIDEO_EXTENSIONS))
                    uploads = gr.Markdown()
                    with gr.Row():
                        fast = gr.Checkbox(False, label="Fast mode (detect every 2nd frame)")
                        side = gr.Checkbox(False, label="Side by side with the original")
                    seconds = gr.Number(0, label="Only the first N seconds (0 = whole clip)", minimum=0, precision=0)
                    with gr.Row():
                        video_btn = gr.Button("Anonymize", variant="primary")
                        cancel_btn = gr.Button("Cancel")
                with gr.Column():
                    video_out = gr.Video(label="Anonymized (latest clip)")
                    files_out = gr.File(label="Download", file_count="multiple", interactive=False)
                    video_stats = gr.JSON(label="Report")
            videos_in.change(describe_uploads, videos_in, uploads)
            job = video_btn.click(run_videos, [videos_in, mode, faces, plates, heads, fast, debug, side, seconds],
                                  [video_out, files_out, video_stats])
            cancel_btn.click(None, cancels=job)
        if LIVE_ENABLED:
            with gr.Tab("Live from folder"):
                with gr.Row():
                    folder = gr.Textbox(default_live_dir(), label="Folder with video clips", scale=4)
                    scan_btn = gr.Button("Scan folder", scale=1)
                found = gr.Markdown()
                with gr.Row():
                    camera = gr.Radio([ALL_CAMERAS], value=ALL_CAMERAS, label="Camera")
                    first = gr.Dropdown([FIRST_CLIP], value=FIRST_CLIP, label="Start from", allow_custom_value=True)
                    follow = gr.Checkbox(False, label="Wait for new clips after the last one")
                with gr.Row():
                    start_btn = gr.Button("Play live", variant="primary")
                    stop_btn = gr.Button("Stop")
                status = gr.Markdown("Not playing")
                screen = gr.HTML()
                scan = [folder], [camera, first, found]
                scan_btn.click(scan_folder, *scan)
                folder.submit(scan_folder, *scan)
                if default_live_dir():
                    demo.load(scan_folder, *scan)
                camera.input(update_clips, [folder, camera], first)
                start_btn.click(start_live, [folder, camera, first, follow, mode, faces, plates, heads, debug],
                                [screen, status])
                stop_btn.click(stop_live, None, status)
                gr.Timer(1.0).tick(live_status, None, status, show_progress="hidden")
        with gr.Tab("Photo"):
            with gr.Row():
                image_in = gr.Image(label="Photo", type="numpy")
                image_out = gr.Image(label="Anonymized")
            image_stats = gr.JSON(label="Regions")
            gr.Button("Anonymize photo", variant="primary").click(
                run_image, [image_in, mode, faces, plates, heads, debug], [image_out, image_stats]
            )
    return demo


if __name__ == "__main__":
    build().queue().launch(
        inbrowser="--open" in sys.argv,
        allowed_paths=[str(OUTPUT_DIR)],
        app_kwargs={"routes": ROUTES},
    )
