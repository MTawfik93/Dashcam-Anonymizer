<p align="center">
  <img src="assets/thumbnail_github.png" alt="Dashcam Anonymizer" width="100%">
</p>

# Dashcam Anonymizer

**Blurs faces and license plates in dashcam footage, so it can be shared, published or used as a dataset.**
Per-frame detectors are combined with a tracker that fills in the frames they miss. It runs on your own machine, on GPU
or CPU, keeps the audio, and needs no cloud API.

![CI](https://github.com/MTawfik93/Dashcam-Anonymizer/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue)
![License](https://img.shields.io/badge/license-Apache--2.0-green)
![Models](https://img.shields.io/badge/models-MIT%20%2F%20Apache--2.0-brightgreen)

<p align="center">
  <img src="assets/demo.gif" alt="Rear camera on a country road: detection view on the left, blurred output on the right" width="100%"><br>
  <em>Rear camera, three cars overtaking. Left: what is detected and tracked. Right: the output. Near the end the
  detector loses the red car's plate; the tracker keeps it covered for 8 more frames, until the plate is too small to
  read.</em>
</p>

**Contents:** [Results](#results-on-real-footage) · [Web app](#the-web-app) · [Features](#features) ·
[How it works](#how-it-works) · [Quickstart](#quickstart) · [Live mode](#live-mode) ·
[Evaluation](#evaluate-on-your-own-footage) · [Limitations](#limitations)

## Results on real footage

Everything here comes from the author's own two-channel 1080p dashcam and is real pipeline output. The unblurred originals
are not shown, because they contain other people's plates. Thick boxes are detections, thin boxes marked `*` are filled in
by the tracker.

**Parking garage, low light, rear camera**

![Parked cars in a garage with blurred plates](assets/results/garage.jpg)

**Country road, car overtaking at speed**

![A red car overtaking, its motion-blurred plate covered](assets/results/road.jpg)

**Close following car, backlit**

![A dark car close behind with its plate blurred](assets/results/follow.jpg)

**Town street, parked cars in shadow**

![A town street with parked cars and a following car](assets/results/town.jpg)

**Front camera, through the windshield**

![A red car ahead with its plate blurred](assets/results/front.jpg)

**Three effects:** blur, pixelate or solid box. For the strongest protection choose `solid`, since it leaves nothing of the
original pixels. It also shows the cost of a recall-first design: the small extra patches are false alarms.

![The same car with blur, pixelate and solid effects](assets/results/effects.jpg)

### Where it struggles

- **Small and distant plates.** Plates under about 20 px wide are often missed. In the garage picture, several cars at the
  back are not covered.
- **Plates the detector loses for good.** The tracker covers a lost plate for 8 frames (0.3 s). If the detector doesn't find
  it again by then, it is no longer hidden.
- **Driving into low sun.** In one 60 s front-camera clip with heavy glare, no plate was found on any of the 170 vehicles
  sampled. Most plates in such frames can't be read by eye either, as the crops below show, but that is not guaranteed:
  other front-camera clips have readable plates.

<p align="center"><img src="assets/results/glare_crops.jpg" alt="Front-camera vehicle crops washed out by glare" width="70%"></p>

**So check the result before you publish it.** `--debug` draws the boxes, which makes this quick.

### Numbers

Speed (`scripts/benchmark.py`, rear camera, first 20 s, RTX 3070 Laptop). The pipeline figure includes decoding, all
detectors, tracking, blur and H.264 encoding:

| Preset | Device | Pipeline FPS | Detector ms / detected frame | 1 min of 25 fps video takes |
|---|---|---:|---:|---:|
| full (every frame) | GPU | 7.0 | 133 | 3 min 34 s |
| fast (every 2nd) | GPU | 14.1 | 120 | 1 min 46 s |
| faster (every 3rd) | GPU | 19.2 | 121 | 1 min 18 s |
| CPU only, every 3rd | CPU | 6.9 | 398 | 3 min 37 s |

In one clear 60 s rear-camera clip, a plate was found on **81%** of the detected vehicles (140 of 172). That is not an
accuracy score, because it counts vehicles whose plate faces away or is hidden. Accuracy on hand-checked frames is being
measured with the [evaluation tools](#evaluate-on-your-own-footage) below and will be added here.

### Tracker test

To measure the tracker on its own, the last detections of real plate tracks were hidden from it, and its predicted boxes
were compared with the hidden ones for up to 8 frames. The settings were tuned on five scenes; these are five other scenes
from the same drive:

| Plates still ≥ 80% covered | Constant speed (before) | Decelerating model (now) |
|---|---:|---:|
| Fast-moving plates (79 frames) | 6% | **99%** |
| Slow-moving plates (589 frames) | 83% | **86%** |

The fast group comes from only a few passing cars. The total blurred area grew from 0.163% to 0.170% of the picture.

## The web app

Start it with `./start_app.sh`, or by double-clicking `start_app.bat` on Windows.

**Upload video.** Drop in one or more clips, including dashcam `.TS` files that browsers can't play. The result plays in the
page and can be downloaded, with a report of what was hidden.

![Upload tab with an anonymized clip, download link and report](assets/app/upload.jpg)

**Live from folder.** Pick a folder, a camera and a starting clip, and watch it anonymized in real time. The status line
shows the speed and the delay ([measurements](#live-mode)).

![Live tab playing an anonymized rear-camera clip](assets/app/live.jpg)

**Label review.** A local page for correcting plate boxes, used to build the test set. Nothing leaves your computer.

![Label review page with plate boxes](assets/app/review.jpg)

<sub>The review page is shown on already blurred frames. In real use it shows the originals.</sub>

## Why

Dashcam owners, fleet operators, insurers and ML teams all need to share road footage, and that footage is
full of personal data: faces and license plates. In the EU, publishing it unredacted can breach the GDPR. Manual
redaction is slow, and generic "blur faces" tools miss distant plates and flicker, because one missed detection in one
frame is enough to leak a plate.

## Features

- **Faces, license plates, and distant pedestrians.** A head-region fallback covers people whose faces are too
  small for a face detector.
- **Vehicle-guided plate search.** A COCO detector finds vehicles, then the plate detector runs again on each
  vehicle crop. A 20 px plate becomes about 5× larger in its car's crop.
- **Temporally stable output.** A tracker interpolates gaps and extends each track backward and forward, to cover
  frames where the detector misses a plate it found nearby in time.
- **Production I/O.** Batch folders, any FFmpeg-readable format (`.TS`, `.MP4`, `.MOV`, …). Audio is kept, and
  GPS, subtitle or data tracks are copied where the container allows it. Writes a JSON report per clip.
- **Three effects:** blur, pixelate, or solid box, with ellipse or rectangle shapes.
- **GPU or CPU** through ONNX Runtime. A `--fast` mode runs detection on every 2nd frame and interpolates the
  rest.
- **Permissive licensing only.** All models are MIT or Apache-2.0, so the code is safe to use in commercial
  client work. See [Models & licenses](#models--licenses).
- **Live mode.** Plays a folder of clips as an anonymized real-time stream in the browser, and can wait for new clips
  as a recorder writes them.
- **Interfaces:** CLI, Python API, Gradio web app, Docker image. 54 unit tests, run in CI.

## How it works

```mermaid
flowchart LR
    A[Video decode<br/>OpenCV] --> B{every N-th<br/>frame}
    B --> S[Scene detector<br/>RF-DETR · COCO]
    B --> F[Face detector<br/>YuNet · parallel CPU thread]
    S -- vehicles --> P[Plate detector<br/>YOLOv9: 2×1 tiles<br/>+ vehicle crops]
    S -- small pedestrians --> H[Head-region<br/>fallback]
    F & P & H --> T[Temporal smoother<br/>track · interpolate · hold<br/>delay buffer]
    B -- skipped frames --> T
    T --> E[Blur / pixelate / solid]
    E --> W[FFmpeg H.264 encode<br/>+ remux audio & data]
```

### Design decisions

| Problem seen on real footage | Decision |
|---|---|
| A plate detected in frames 10, 11, 14 is missed in frames 12–13, so it leaks for 80 ms | A **delay buffer** of `max(max_gap, hold_backward)` frames. Frames are released only once no future detection can change them, so gaps get *interpolated*, not just extrapolated. |
| Plates are often first detected a few frames late, as the car approaches | **Backward hold:** new tracks are applied retroactively to the frames before their first detection. |
| A plate on an overtaking car moves faster than its own width per frame, so IoU between frames is 0 and tracks fragment | **Centre-distance fallback** in data association. |
| When the detector loses that car, a constant-speed prediction runs ahead of it: passing traffic slows down in the image because of perspective | The held box follows a **decelerating motion model**, never gets smaller than the recent detections, and covers the range between a slow and a fast guess. See [Tracker test](#tracker-test). |
| Distant plates are only ~20 px wide after resizing the frame to 640 px | **2×1 tiling** plus a second, **vehicle-guided** pass. Inside a vehicle crop, a lower threshold is safe when combined with a geometric prior (plate-like aspect ratio, lower part of the vehicle). |
| The COCO detector labels the camera car's own hood as a "car" | An **ego-vehicle filter** drops vehicle boxes wider than 60% of the frame. |
| Stop signs and car rears score 0.55–0.6 as "faces" | Face threshold set to 0.7 (real faces score > 0.8). Distant pedestrians are handled by the head fallback instead. |
| The YuNet face detector runs on CPU only (OpenCV DNN) | It runs in a **parallel thread** while the GPU runs the ONNX stages. |

## Quickstart

```bash
git clone https://github.com/MTawfik93/Dashcam-Anonymizer.git
cd Dashcam-Anonymizer
pip install -e ".[app]"            # CPU
pip install -e ".[app,gpu]"        # NVIDIA GPU (see note below)
```

FFmpeg must be on `PATH` (`winget install ffmpeg`, `brew install ffmpeg`, `apt install ffmpeg`). Models
(~130 MB) download automatically on first use.

### CLI

```bash
# one clip -> clip_anonymized.mp4 (+ JSON report)
dashcam-anonymize drive.mp4 --report

# whole SD card dump, recursively, pixelate, 2x faster
dashcam-anonymize D:/DCIM -o D:/DCIM_anonymized --recursive --mode pixelate --fast

# review what was detected (thick = detected, thin * = filled in by tracker), side by side with the original
dashcam-anonymize drive.mp4 --debug --side-by-side

# custom settings
dashcam-anonymize drive.mp4 -c configs/default.yaml
```

Every option is documented in [`configs/default.yaml`](configs/default.yaml).

### Python API

```python
from dashcam_anonymizer import Anonymizer, AnonymizerConfig

cfg = AnonymizerConfig()
cfg.effect.mode = "pixelate"
report = Anonymizer(cfg).process_video("drive.mp4", "drive_safe.mp4")
print(report.processing_fps, report.regions_by_class)
```

### Web app

```bash
./start_app.sh       # finds the Python environment, starts the app and opens the browser
```

On Windows, double-click `start_app.bat` (it runs the same script through Git Bash), or run `python app.py`.
See the [screenshots](#the-web-app). Results are also saved to `outputs/web/`. In the Live tab, cameras (`CH1`, `CH2`, ...)
are read from the file names, and *Wait for new clips* keeps following a folder that is still being recorded to.

### Live mode

Offline processing runs at 7 fps, so live mode is a separate engine (`live.py`). Decoding, detection and display run
in parallel threads. Every frame gets a quick plate search, because the plate of a passing car may be visible for only
one or two frames. The full pass (faces, pedestrians, a closer look at the two largest vehicles) runs at least every
6th frame, and the same temporal smoother fills the gaps. Frames there was no time to check are dropped, never shown,
and if a detector fails the stream stops.

Measured with `scripts/benchmark_live.py` on two 10 s rear-camera segments (RTX 3070 Laptop, 1080p at 25 fps). The
reference is the same models at full quality on the same frames, not hand-made labels:

| Segment | Frames shown | Delay | Plates ≥ 20 px wide hidden | Plates < 20 px | Distant heads |
|---|---:|---:|---:|---:|---:|
| Parking garage | 20.8 fps | 0.8 s | 96% (386 / 403) | 11% (8 / 75) | 54% (15 / 28) |
| Road | 21.6 fps | 0.7 s | 96% (70 / 73) | 43% (114 / 264) | 15% (2 / 13) |

The frame rate drops when something else uses the GPU at the same time, such as an upload being processed.

Live mode is for monitoring and previews. For footage you will publish, use the upload tab or the CLI: they check
every frame at full quality. The live picture has no sound.

When the app is reachable from other machines (Docker, a server), the Live tab is hidden until `ANONYMIZER_LIVE_ROOT`
names the folder it may open.

### Docker

```bash
docker build -t dashcam-anonymizer .
docker run --rm -v "$PWD:/data" dashcam-anonymizer /data/drive.mp4 -o /data/drive_safe.mp4
docker run --rm -p 7860:7860 --entrypoint python dashcam-anonymizer app.py
```

> **GPU note:** `onnxruntime-gpu` must match your NVIDIA driver. With an older driver (CUDA 12.x), pin
> `onnxruntime-gpu==1.22.0` and install `nvidia-cudnn-cu12==9.1.0.70 nvidia-cublas-cu12==12.4.* nvidia-cuda-runtime-cu12==12.4.*`.
> The tool falls back to CPU automatically and logs the provider it actually uses.

## Evaluate on your own footage

```bash
# 1. sample frames evenly and pre-label them with three detector setups (YOLO format)
python scripts/extract_frames.py D:/dashcam/clips -o datasets/plates --plates-only \
    -c configs/prelabel.yaml configs/prelabel_large.yaml configs/default.yaml

# 2. correct the boxes in the browser; everything stays on your computer
python scripts/review_labels.py datasets/plates

# 3. score coverage recall, box recall/precision and pixel coverage on the reviewed frames
python scripts/evaluate.py datasets/plates --out results/eval.md
```

The pre-labels turn labeling into a review task, which is several times faster than drawing boxes from scratch.

## Limitations

- **Plate model.** The pretrained YOLOv9 plate detector was trained on clear plates. Recall drops on motion blur,
  heavy glare, and plates under ~20 px. The planned fix is fine-tuning on pseudo-labeled dashcam frames (see
  roadmap).
- **Head fallback.** It occasionally fires on poles or signs at a distance, which blurs a small extra patch.
  For anonymization, a false positive costs much less than a false negative.
- **Speed.** About 7–8 fps at full quality on a laptop RTX 3070, mostly from running several detectors per frame.
  Use `--fast` or `--detect-every 3` for roughly 2–3× more speed, or live mode for real-time playback at reduced
  reach.
- **GPS tracks.** These are copied only when stored as a separate stream. Many dashcams burn GPS into the image,
  or into a proprietary sidecar file, and both are left untouched.

## Roadmap

- [ ] Fine-tune RF-DETR on dashcam plates, using pseudo-labels from this pipeline plus human review
- [ ] TensorRT engines and batched inference for the plate detector
- [ ] Per-class `min_hits`, and a GPU face detector (SCRFD-style, ONNX)
- [ ] Optional blurring of burned-in GPS/timestamp overlays

## Project structure

```
src/dashcam_anonymizer/
  config.py      typed config + YAML overrides
  detectors.py   YuNet faces, YOLOv9 plates (tiles + vehicle crops), RF-DETR scene, head fallback
  temporal.py    tracker, interpolation, holds, delay buffer
  effects.py     blur / pixelate / solid, rect / ellipse
  video.py       OpenCV decode, FFmpeg encode + audio/data remux
  pipeline.py    Anonymizer: images and videos, JSON reports
  live.py        real-time playback of a folder of clips
  cli.py         dashcam-anonymize command
app.py           Gradio web app: upload, live, photo (also works as a Hugging Face Space)
start_app.sh     starts the web app (start_app.bat: double-click version for Windows)
scripts/         extract_frames.py · review_labels.py · evaluate.py · benchmark.py · benchmark_live.py
tests/           54 unit tests (no model downloads needed)
```

## Models & licenses

| Component | Model | License |
|---|---|---|
| Faces | [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (OpenCV zoo) | MIT |
| Plates | YOLOv9-t 640 end-to-end, from [open-image-models](https://github.com/ankandrew/open-image-models) | MIT |
| Vehicles & people | [RF-DETR](https://github.com/roboflow/rf-detr) small (COCO), ONNX export from open-image-models | Apache-2.0 |
| This code | — | Apache-2.0 |

No AGPL dependencies are used, so the tool can be embedded in proprietary products.

## License

[Apache-2.0](LICENSE) © 2026 Mohamed Tawfik
