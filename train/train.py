"""Fine-tune YOLOv8 on the merged BMETT-Drone dataset. Runs on Kaggle (GPU T4 x2).

Start it from the repo root with:
    uvx kaggle kernels push -p train --accelerator NvidiaTeslaT4

Results (weights, curves, test scores) are saved in the run's Output tab.
Set SMOKE_TEST = True first after any change: it checks the whole pipeline in
a few minutes on 2% of the data. Its scores mean nothing.
"""

import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SMOKE_TEST = False
MODEL = "yolov8s.pt"  # v1 used yolov8n (person mAP50 0.38); s is ~3x the size, fewer epochs fit
IMAGE_SIZE = 960  # people are tiny from 40-60 m; 640 loses many of them
MAX_HOURS = 8  # Kaggle stops a run at 12 h, so leave room for the test step


def main() -> None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics>=8.2,<9"])
    import torch
    from ultralytics import YOLO

    found = [p for p in Path("/kaggle/input").rglob("data.yaml") if (p.parent / "images").is_dir()]
    if len(found) != 1:
        raise SystemExit(f"Expected one merged dataset under /kaggle/input, found: {found}")
    # Kaggle's mounted input reads at ~2 MB/s per file, so train from a local copy.
    local = Path("/tmp/dataset")
    files = [p for p in found[0].parent.rglob("*") if p.is_file()]
    targets = [local / p.relative_to(found[0].parent) for p in files]
    for folder in {t.parent for t in targets}:
        folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(32) as pool:
        list(pool.map(shutil.copyfile, files, targets))
    data = str(local / "data.yaml")
    for folder in sorted(local.glob("*/t*")) + sorted(local.glob("*/val")):
        print(folder.parent.name, folder.name, sum(1 for _ in folder.iterdir()), "files")
    gpus = list(range(torch.cuda.device_count()))
    if not gpus:
        raise SystemExit("No GPU. Turn on 'GPU T4 x2' in the Kaggle settings.")

    length = {"epochs": 1, "fraction": 0.02} if SMOKE_TEST else {"time": MAX_HOURS}
    YOLO(MODEL).train(
        data=data, imgsz=IMAGE_SIZE, batch=8 * len(gpus), device=gpus, workers=2, seed=0,
        project="/kaggle/working/runs", name="train", exist_ok=True, **length,
    )

    # Report the test split: it was never used to pick the best epoch.
    best = "/kaggle/working/runs/train/weights/best.pt"
    metrics = YOLO(best).val(
        data=data, split="test", max_det=500, imgsz=IMAGE_SIZE, batch=8, device=0, workers=2,
        project="/kaggle/working/runs", name="test", exist_ok=True,
    )
    scores = {
        metrics.names[c]: dict(zip(("precision", "recall", "mAP50", "mAP50-95"), map(float, metrics.class_result(i))))
        for i, c in enumerate(metrics.ap_class_index)
    }
    Path("/kaggle/working/test_scores.json").write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
