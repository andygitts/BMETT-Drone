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

### ARM64 Windows (e.g. Snapdragon laptops)

On a normal **x64** Windows, Mac or Linux machine, the plain
`pip install -r requirements.txt` above works; skip this section.

To check which one you have, run `$env:PROCESSOR_ARCHITECTURE` in PowerShell.
If it says `ARM64`, the plain install fails, for three reasons:

1. **PyTorch:** PyPI has no ARM64 Windows build. PyTorch hosts a **CPU-only**
   build on its own server, download.pytorch.org.
2. **OpenCV:** the only ARM64 Windows build is **OpenCV 5**. Left alone, pip
   tries to compile OpenCV 4 and numpy from source and fails. Telling pip "no
   compiling" makes it pick OpenCV 5. `infer/baseline.py` works with it.
3. **PyYAML:** it has no ARM64 Windows build, and its optional C speed-up needs
   Microsoft's C++ Build Tools. Setting `PYYAML_FORCE_LIBYAML=0` builds the
   pure-Python version instead. It behaves the same, just a little slower.

Run these in order, in PowerShell from the repo root. Install the **ARM64**
Python 3.11 first (`winget install -e --id Python.Python.3.11` picks it
automatically on ARM64):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 1. PyTorch, CPU build, from PyTorch's own server
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 2. PyYAML without its C extension
$env:PYYAML_FORCE_LIBYAML = "0"
pip install "pyyaml>=6.0"
Remove-Item Env:PYYAML_FORCE_LIBYAML

# 3. Everything else, never compiling these from source (this picks OpenCV 5)
pip install -r requirements.txt --only-binary=numpy,opencv-python,opencv-python-headless,torch,torchvision

python -m pytest   # should report all tests passed
```

With CPU-only PyTorch, inference is slow and training is very slow. Train on
Colab or Kaggle instead.

#### Reproducing the exact environment: requirements-lock.txt

[requirements-lock.txt](requirements-lock.txt) is the output of `pip freeze`
from a working ARM64 Windows setup (Python 3.11.9, torch 2.13.0+cpu, OpenCV
5.1.0, ultralytics 8.4.228). Use it to get exactly the same versions, e.g. when
a result needs reproducing:

```powershell
$env:PYYAML_FORCE_LIBYAML = "0"
pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu --only-binary=numpy,opencv-python,torch,torchvision
Remove-Item Env:PYYAML_FORCE_LIBYAML
```

The lock file is pinned to this ARM64 setup: CPU-only PyTorch and OpenCV 5.
**On x64 machines, use `requirements.txt` instead**, so you get the right
PyTorch for your hardware. `requirements.txt` stays the source of truth for
which packages the project needs. After changing it, regenerate the lock with
`pip freeze > requirements-lock.txt` from inside a working venv.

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

### 2. Build the training dataset

The model is fine-tuned on several public drone datasets merged into five
classes (see [data.yaml](data.yaml)): `person`, `fire`, `smoke`,
`water`, `rubble`. There is no "lying person" class: none of the datasets we
have labels lying people.

1. **Download the datasets by hand** and unzip each one into
   `data/raw/<name>/`. [docs/datasets.md](docs/datasets.md) has the links, the
   expected folder layout, and the licence status for each. Read the licence
   notes before using any of them.
2. **Merge** into `data/merged/` (YOLO format):

   ```powershell
   python scripts/merge_datasets.py                       # every dataset found
   python scripts/merge_datasets.py --sources sard dfire  # only some
   python scripts/merge_datasets.py --link                # hard-link instead of copying
   ```

   For each dataset it prints box counts per class and split, what it
   skipped, and how the train/val/test split was made. Read the
   "split method" line: if it says the source video is **not detectable**,
   frames from one video may sit in both train and test.
3. **Check** the result and look at some labelled images:

   ```powershell
   python scripts/check_dataset.py --preview 20 --find-duplicates
   ```

   This finds labels with no image (and the reverse), bad class ids,
   un-normalised or out-of-bounds boxes, videos split across train and test,
   and identical photos in two splits. Previews go to `runs/label_preview/`.
   It exits with code 1 if anything is wrong.

Water comes from FloodNet (converter written, dataset not downloaded yet).
Rubble (DRespNeT) is still a **TODO stub**, so `check_dataset.py` shows 0
rubble boxes.

### 3. Train on Kaggle

[train/train.py](train/train.py) fine-tunes YOLOv8 (size set by `MODEL`) on Kaggle's free GPUs, then
scores it on the test split. The dataset and the runs are private on Kaggle.

```powershell
uvx kaggle auth login                                        # once
uvx kaggle kernels push -p train --accelerator NvidiaTeslaT4
uvx kaggle kernels status andrewgittens/bmett-drone-train
uvx kaggle kernels output andrewgittens/bmett-drone-train -p runs/kaggle
```

To run it from another account, change the usernames in
`train/kernel-metadata.json`.

### 4. Run the fine-tuned detector (people + hazards)

See [docs/test_plan.md](docs/test_plan.md) for how to field-test it.

```powershell
python infer/detect.py "path\to\video.mp4" --show
```

Uses `weights/bmett_v1.pt` by default (`--model` for others) at 960 px.

- **Green**: person, moving. **Orange, thick, "CHECK FIRST"**: a person who
  has stayed still for `--stationary-seconds`.
- **Red** fire, **light grey** smoke, **blue** water, **brown** rubble.
  Water and rubble have no training data yet, so the model won't find them.
- **Dashed grey "unknown <class>"**: confidence below `--unknown-below`
  (default 0.40). Shown, not hidden, and not counted.
- Every box shows its confidence. No box does not mean "safe".

## Tests

```powershell
python -m pytest
```

The tests build tiny fake datasets in a temporary folder, so they need no
downloads. They cover each dataset's label mapping and each failure that
`check_dataset.py` should catch.

## Planned workflow

The fine-tuned detector with hazard classes and the field test plan come next. Do not treat the person-only baseline as a trained
scene-awareness model.

## Data and generated files

The merged training labels, split manifests and `data.yaml` in `data/merged/`
are in version control. The images are not (13 GB, too big for GitHub): download
the raw datasets and run `scripts/merge_datasets.py` to rebuild them.

Raw datasets, model weights and inference outputs are also local only. Do not
commit images, model weights, or secrets.
