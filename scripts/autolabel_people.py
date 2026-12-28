"""Add the missing 'person' labels to D-Fire with a stock COCO model.

D-Fire only labels fire and smoke, but many of its photos (street, CCTV,
firefighter scenes) contain people. Left unlabelled, they teach our model
"a person is background". These are ground-level photos, where a COCO-trained
YOLO is reliable, so we keep only its confident detections (default 0.5).

Writes one YOLO label file per image, person boxes only, to
data/raw/dfire_people/<image stem>.txt. merge_dfire() adds them as class
'person' if that folder exists. Delete the folder to undo.

These are MACHINE labels, not human ones. They're counted separately in the
merge printout and noted in docs/datasets.md.

Usage (from the repo root):
    python scripts/autolabel_people.py                 # all D-Fire images
    python scripts/autolabel_people.py --limit 50      # quick look first
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]
COCO_PERSON = 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Auto-label people in D-Fire images with a COCO model.")
    parser.add_argument("--images", type=Path, default=REPO_ROOT / "data" / "raw" / "dfire")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "raw" / "dfire_people")
    parser.add_argument("--model", default=str(REPO_ROOT / "weights" / "yolov8m.pt"),
                        help="COCO weights (downloaded by Ultralytics if missing)")
    parser.add_argument("--conf", type=float, default=0.5, help="Keep detections at or above this (default 0.5)")
    parser.add_argument("--limit", type=int, default=0, help="Only the first N images (0 = all)")
    args = parser.parse_args()

    images = sorted(p for p in args.images.rglob("*.jpg") if not p.name.startswith("._"))
    if args.limit:
        images = images[: args.limit]
    if not images:
        raise SystemExit(f"No images under {args.images}")
    args.out.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.model)

    with_people = boxes_total = 0
    for image_path in tqdm(images, desc="auto-labelling people", unit="img"):
        out_file = args.out / f"{image_path.stem}.txt"
        if out_file.exists():  # resumable: skip images done in an earlier run
            continue
        result = model.predict(str(image_path), classes=[COCO_PERSON], conf=args.conf, verbose=False)[0]
        lines = [f"{COCO_PERSON} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for x, y, w, h in result.boxes.xywhn.tolist()]
        out_file.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
        with_people += bool(lines)
        boxes_total += len(lines)
    print(f"Done. {with_people} images got people, {boxes_total} person boxes (this run). Output: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
