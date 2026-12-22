"""Check a merged YOLO dataset for mistakes before spending hours training on it.

Checks:
  * every label file has a matching image, and every image has a label file
    (an EMPTY label file is fine: it means "nothing in this image")
  * every label line has 5 numbers: class x_center y_center width height
  * class ids are 0..5 (whatever data.yaml lists)
  * coordinates are normalised (0..1) and the box stays inside the image
  * no two images share a name in the same split (e.g. a.jpg and a.png)
  * no source video ends up in more than one split (uses data/merged/manifests/)
  * with --find-duplicates: no identical image file sits in two splits

Then it prints per-class and per-source counts. With --preview N it also
saves N random images with their boxes drawn, so you can eyeball the labels.

Usage (from the repo root):
    python scripts/check_dataset.py
    python scripts/check_dataset.py --preview 20       # writes runs/label_preview/
    python scripts/check_dataset.py --verify-images    # also open every image (slower)
    python scripts/check_dataset.py --find-duplicates  # catch the same photo in train and test

Exit code is 1 if any problem was found, so it can be used in scripts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import yaml
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "merged"
DEFAULT_DATA_YAML = REPO_ROOT / "data.yaml"
DEFAULT_PREVIEW_DIR = REPO_ROOT / "runs" / "label_preview"

SPLITS = ("train", "val", "test")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
EPS = 1e-6  # small tolerance for rounding in label files

# One colour per class for previews (RGB).
PREVIEW_COLOURS = [(0, 200, 0), (0, 120, 255), (255, 60, 0), (160, 160, 160), (0, 200, 255), (200, 140, 0)]


# ---------------------------------------------------------------------------
# Single-line and single-file checks (these are what the tests exercise)
# ---------------------------------------------------------------------------
def check_label_line(line: str, num_classes: int) -> Tuple[Optional[int], Optional[str]]:
    """Check one label line. Returns (class_id, None) if OK, or (None, error)."""
    parts = line.split()
    if len(parts) != 5:
        return None, f"expected 5 values, got {len(parts)}"
    try:
        class_value = float(parts[0])
        x, y, w, h = (float(v) for v in parts[1:])
    except ValueError:
        return None, "non-numeric value"
    if not class_value.is_integer():
        return None, f"class id {parts[0]} is not a whole number"
    class_id = int(class_value)
    if not 0 <= class_id < num_classes:
        return None, f"class id {class_id} outside 0..{num_classes - 1}"
    if not all(0.0 - EPS <= v <= 1.0 + EPS for v in (x, y, w, h)):
        return None, "coordinates not normalised to 0..1 (pixel values?)"
    if w <= 0 or h <= 0:
        return None, "box has zero width or height"
    if x - w / 2 < -EPS or x + w / 2 > 1 + EPS or y - h / 2 < -EPS or y + h / 2 > 1 + EPS:
        return None, "box extends outside the image"
    return class_id, None


def check_label_file(path: Path, num_classes: int) -> Tuple[List[str], Counter]:
    """Check every line of one label file. Returns (errors, class_counts)."""
    errors: List[str] = []
    counts: Counter = Counter()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        class_id, error = check_label_line(line, num_classes)
        if error:
            errors.append(f"{path.name} line {line_number}: {error}")
        else:
            counts[class_id] += 1
    return errors, counts


def source_of(file_name: str) -> str:
    """merge_datasets.py names files '<source>__<name>'; anything else is 'unknown'."""
    return file_name.split("__", 1)[0] if "__" in file_name else "unknown"


# ---------------------------------------------------------------------------
# Whole-dataset checks
# ---------------------------------------------------------------------------
@dataclass
class Report:
    errors: List[str] = field(default_factory=list)
    images: Counter = field(default_factory=Counter)  # split -> images
    empty_images: Counter = field(default_factory=Counter)  # split -> images with no boxes
    boxes: Counter = field(default_factory=Counter)  # (split, class_id) -> boxes
    source_images: Counter = field(default_factory=Counter)  # (source, split) -> images
    source_boxes: Counter = field(default_factory=Counter)  # (source, class_id) -> boxes
    labelled_images: List[Tuple[str, Path, Path]] = field(default_factory=list)  # (split, image, label)


def pair_split(images_dir: Path, labels_dir: Path, split: str, report: Report) -> List[Tuple[Path, Path]]:
    """Match images to labels by file stem. Records missing/duplicate files as errors."""
    images = {}
    if images_dir.is_dir():
        for path in sorted(images_dir.iterdir()):
            if path.suffix.lower() not in IMAGE_EXTS:
                continue
            if path.stem in images:
                report.errors.append(f"{split}: two images named '{path.stem}' ({images[path.stem].name}, {path.name})")
            images[path.stem] = path
    labels = {p.stem: p for p in sorted(labels_dir.glob("*.txt"))} if labels_dir.is_dir() else {}

    for stem in sorted(set(images) - set(labels)):
        report.errors.append(f"{split}: image has no label file: {images[stem].name}")
    for stem in sorted(set(labels) - set(images)):
        report.errors.append(f"{split}: label file has no image: {labels[stem].name}")
    return [(images[stem], labels[stem]) for stem in sorted(set(images) & set(labels))]


def verify_image(path: Path) -> Optional[str]:
    """Return an error if the image file can't be opened."""
    try:
        with Image.open(path) as img:
            img.verify()
    except Exception as exc:  # broad on purpose: any decode failure is a problem
        return f"unreadable image {path.name}: {exc}"
    return None


def check_split_leakage(manifest_dir: Path) -> List[str]:
    """Return an error for every source-video group found in more than one split."""
    errors = []
    if not manifest_dir.is_dir():
        return errors
    for manifest in sorted(manifest_dir.glob("*.csv")):
        splits_per_group = defaultdict(set)
        with open(manifest, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                splits_per_group[row["group"]].add(row["split"])
        for group, splits in sorted(splits_per_group.items()):
            if len(splits) > 1:
                errors.append(f"{manifest.stem}: video group '{group}' is in several splits {sorted(splits)}")
    return errors


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_cross_split_duplicates(images: List[Tuple[str, Path]]) -> List[str]:
    """Return an error for every image file whose exact bytes appear in two splits.

    Catches copies like the HERIDAL Zenodo repack, where many test images are
    identical to training images. Only exact copies are found, not near-duplicates.
    """
    seen = defaultdict(list)  # md5 -> [(split, path), ...]
    for split, path in images:
        seen[file_md5(path)].append((split, path))
    errors = []
    for copies in seen.values():
        if len({split for split, _ in copies}) > 1:
            names = ", ".join(f"{split}/{path.name}" for split, path in copies)
            errors.append(f"identical image in several splits: {names}")
    return errors


def run_checks(
    data_dir: Path, num_classes: int, verify_images: bool = False, find_duplicates: bool = False
) -> Report:
    """Run every check over data_dir (which holds images/ and labels/)."""
    report = Report()
    if not (data_dir / "images").is_dir():
        report.errors.append(f"no images/ folder in {data_dir}. Run scripts/merge_datasets.py first.")
        return report

    for split in SPLITS:
        pairs = pair_split(data_dir / "images" / split, data_dir / "labels" / split, split, report)
        for image_path, label_path in pairs:
            errors, counts = check_label_file(label_path, num_classes)
            report.errors.extend(f"{split}: {e}" for e in errors)
            if verify_images:
                error = verify_image(image_path)
                if error:
                    report.errors.append(f"{split}: {error}")
            source = source_of(image_path.name)
            report.images[split] += 1
            report.source_images[(source, split)] += 1
            if not counts:
                report.empty_images[split] += 1
            for class_id, n in counts.items():
                report.boxes[(split, class_id)] += n
                report.source_boxes[(source, class_id)] += n
            report.labelled_images.append((split, image_path, label_path))

    report.errors.extend(check_split_leakage(data_dir / "manifests"))
    if find_duplicates:
        report.errors.extend(check_cross_split_duplicates([(s, img) for s, img, _ in report.labelled_images]))
    return report


def print_report(report: Report, class_names: List[str], max_errors: int) -> None:
    print("\nBoxes per class")
    print(f"  {'class':<16}" + "".join(f"{s:>9}" for s in SPLITS) + f"{'total':>9}")
    for class_id, name in enumerate(class_names):
        row = [report.boxes[(s, class_id)] for s in SPLITS]
        flag = "   <- no examples yet" if sum(row) == 0 else ""
        print(f"  {name:<16}" + "".join(f"{n:>9}" for n in row) + f"{sum(row):>9}{flag}")
    print(f"  {'images':<16}" + "".join(f"{report.images[s]:>9}" for s in SPLITS) + f"{sum(report.images.values()):>9}")
    print(f"  {'(no boxes)':<16}" + "".join(f"{report.empty_images[s]:>9}" for s in SPLITS))

    sources = sorted({source for source, _ in report.source_images})
    if sources:
        print("\nImages per source")
        print(f"  {'source':<16}" + "".join(f"{s:>9}" for s in SPLITS))
        for source in sources:
            print(f"  {source:<16}" + "".join(f"{report.source_images[(source, s)]:>9}" for s in SPLITS))
        print("\nBoxes per source and class")
        short = [name[:9] for name in class_names]
        print(f"  {'source':<16}" + "".join(f"{n:>10}" for n in short))
        for source in sources:
            print(f"  {source:<16}" + "".join(f"{report.source_boxes[(source, c)]:>10}" for c in range(len(class_names))))

    if report.errors:
        print(f"\nPROBLEMS FOUND: {len(report.errors)}")
        for error in report.errors[:max_errors]:
            print(f"  - {error}")
        if len(report.errors) > max_errors:
            print(f"  ... and {len(report.errors) - max_errors} more (use --max-errors to see more)")
    else:
        print("\nNo problems found.")


# ---------------------------------------------------------------------------
# Previews
# ---------------------------------------------------------------------------
def load_font(size: int):
    """A readable font if one is installed, otherwise PIL's small built-in one."""
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def make_previews(
    report: Report, count: int, out_dir: Path, class_names: List[str], seed: int = 0
) -> List[Path]:
    """Save `count` random images with their boxes and class names drawn on them."""
    if not report.labelled_images or count <= 0:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    chosen = random.Random(seed).sample(report.labelled_images, min(count, len(report.labelled_images)))
    written = []
    for split, image_path, label_path in chosen:
        with Image.open(image_path) as img:
            img = img.convert("RGB")
        draw = ImageDraw.Draw(img)
        width, height = img.size
        line_width = max(2, width // 500)  # thicker lines on big images
        font = load_font(max(12, width // 80))
        for line in label_path.read_text(encoding="utf-8").splitlines():
            class_id, error = check_label_line(line, len(class_names)) if line.strip() else (None, "blank")
            if error:
                continue
            _, x, y, w, h = (float(v) for v in line.split())
            x1, y1 = (x - w / 2) * width, (y - h / 2) * height
            x2, y2 = (x + w / 2) * width, (y + h / 2) * height
            colour = PREVIEW_COLOURS[class_id % len(PREVIEW_COLOURS)]
            draw.rectangle([x1, y1, x2, y2], outline=colour, width=line_width)
            text = class_names[class_id]
            text_box = draw.textbbox((x1, y1), text, font=font)
            text_h = text_box[3] - text_box[1]
            # Label above the box, or just inside it if the box touches the top edge.
            top = y1 - text_h - 4 if y1 - text_h - 4 >= 0 else y1
            draw.rectangle([x1, top, x1 + text_box[2] - text_box[0] + 4, top + text_h + 4], fill=colour)
            draw.text((x1 + 2, top + 1), text, fill=(0, 0, 0), font=font)
        out_path = out_dir / f"{split}__{image_path.stem}.jpg"
        img.save(out_path, quality=90)
        written.append(out_path)
    return written


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def load_class_names(data_yaml: Path) -> List[str]:
    content = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names = content["names"]
    return [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Check a merged YOLO dataset and optionally preview labels.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR,
                        help="Dataset folder with images/ and labels/ (default: data/merged)")
    parser.add_argument("--data-yaml", type=Path, default=DEFAULT_DATA_YAML,
                        help="YAML with the class names (default: data.yaml)")
    parser.add_argument("--preview", type=int, default=0, metavar="N",
                        help="Save N random images with boxes drawn")
    parser.add_argument("--preview-dir", type=Path, default=DEFAULT_PREVIEW_DIR,
                        help="Where previews go (default: runs/label_preview, git-ignored)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for picking previews")
    parser.add_argument("--verify-images", action="store_true", help="Also open every image to check it decodes")
    parser.add_argument("--find-duplicates", action="store_true",
                        help="Also find identical image files in different splits (reads every file)")
    parser.add_argument("--max-errors", type=int, default=30, help="How many problems to print (default: 30)")
    args = parser.parse_args(argv)

    class_names = load_class_names(args.data_yaml)
    print(f"Checking {args.data} ({len(class_names)} classes)")
    report = run_checks(args.data, len(class_names), args.verify_images, args.find_duplicates)
    print_report(report, class_names, args.max_errors)

    if args.preview:
        written = make_previews(report, args.preview, args.preview_dir, class_names, args.seed)
        print(f"\nSaved {len(written)} preview images to {args.preview_dir}")
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
