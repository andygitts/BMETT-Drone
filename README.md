# BMETT-Drone

BMETT-Drone is a student project exploring how drone video can help emergency
responders notice people and possible hazards at an incident scene. It is an
attention aid, not a triage or safety decision system. Outputs must include
confidence; low-confidence areas should be treated as **unknown**, and an
area with no detections must never be described as safe.

The initial baseline uses a DJI Mini 2 SE video and a pretrained YOLOv8n model
to detect and track people. It draws detections, displays a live count and a
configurable stationary-track count, and saves an annotated video. This
baseline detects people only; it does not detect hazards or determine whether
anyone needs assistance.

## Requirements

- Python 3.11 or newer. Check with `py --list`. If only an older version
  (e.g. 3.8) is listed, install 3.11+ from https://www.python.org/downloads/
  first; the pinned numpy/Ultralytics versions will not install on 3.8.
- A video file readable by OpenCV
- Internet access on the first baseline run if the YOLOv8n weights are not
  already available locally. The weights are downloaded by Ultralytics, not
  stored in this repository.

Create and activate a virtual environment, then install the project
dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell refuses to run `Activate.ps1` ("running scripts is disabled on
this system"), allow local scripts for your user once, then activate again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Installing Ultralytics may also install PyTorch and can require a substantial
download. Choose a CPU- or GPU-appropriate PyTorch setup if needed; the baseline
lets Ultralytics choose the device automatically.

## Current workflow

### 1. Run the person-detection baseline

From the repository root, provide a video path. The annotated MP4 is written
beside the input by default:

```powershell
python infer/baseline.py "path\to\incident-video.mp4" --show
```

Use `--output` to choose another output path, `--stationary-seconds` to set
how long a track must remain nearly still before it is counted as stationary,
and `--movement-threshold` to set the maximum movement in pixels:

```powershell
python infer/baseline.py "path\to\incident-video.mp4" `
  --output "path\to\annotated.mp4" `
  --stationary-seconds 5 `
  --movement-threshold 12
```

Omit `--show` to process without opening a display window. Press `q` in the
window to stop early.

Other options:

| Option | Default | What it does |
|---|---|---|
| `--conf` | 0.10 | Lowest confidence the detector reports at all |
| `--unknown-below` | 0.40 | Detections below this are drawn grey as **unknown** and not counted as people |
| `--imgsz` | 640 | Model input size; try `1280` for 40–60 m footage (slower) |
| `--model` | `yolov8n.pt` | Weights to use (later: your fine-tuned model) |

### Reading the output

- **Green box**: person, confident, moving. **Orange**: person, confident,
  stationary. **Grey "unknown"**: low confidence. Someone should look.
- Every box shows its confidence. The counters are estimates, not triage
  decisions.
- **An area with no box is not "safe"**. The detector misses people, especially
  small, partly hidden, or lying ones. Every output frame carries a reminder.

### Known limitations of the baseline

- **"Stationary" is measured in image pixels.** If the drone drifts, pans, or
  changes altitude, a still person can appear to move (and a walking person can
  appear still if the camera follows them). It works best on hovering footage.
  The right `--movement-threshold` also depends on altitude: 12 px is a lot at
  60 m and very little at 20 m.
- The stock `yolov8n` model was trained on ground-level photos (COCO), so it
  misses many small top-down people. Fine-tuning on aerial data (later steps)
  is what addresses this.
- The output uses the `mp4v` codec. VLC plays it; some browsers and PowerPoint
  may not. Re-encode with e.g.
  `ffmpeg -i in_annotated.mp4 -c:v libx264 out.mp4` if needed.

## Planned workflow

Dataset conversion and merging, the training notebook, and the evaluation
plan will be added in later setup steps. Do not treat this person-only
baseline as a trained scene-awareness model.

## Data and generated files

Raw and merged datasets belong under `data/`; model weights and inference
outputs are local/generated files. These are excluded from version control.
Do not commit datasets, model weights, or secrets.
