"""Merge several public drone datasets into ONE YOLO dataset with our 5 classes.

Unified classes (must match data.yaml at the repo root):
    0 person   1 fire   2 smoke   3 water   4 rubble

Each source dataset has its own function (merge_visdrone, merge_sard, ...).
Every function does the same four steps:
    1. Check the source folder exists (print a clear message if it doesn't).
    2. Read that dataset's own label format and map its labels to our classes.
    3. Decide train/val/test for every image (see "How splits are chosen").
    4. Write images + YOLO .txt labels into data/merged/, then print counts.

Output layout (what Ultralytics expects):
    data/merged/images/{train,val,test}/<source>__<name>.jpg
    data/merged/labels/{train,val,test}/<source>__<name>.txt
    data/merged/manifests/<source>.csv    # where every output file came from
    data/merged/data.yaml                 # lets you zip data/merged on its own

YOLO label format, one line per box, all numbers normalised to 0..1:
    <class_id> <x_center> <y_center> <width> <height>

How splits are chosen
---------------------
Frames from the same video look almost identical. If one frame is in train
and its neighbour is in test, the test score is inflated. So:
  * If a dataset ships its own train/val/test folders, we keep them.
  * Otherwise images are grouped by source video (when the file names let us
    tell), and each whole group goes to one split. The split is picked from
    a hash of the group name, so it is the same every time you run this.
  * If we can't tell which video an image came from, we split per image and
    say so in the printed summary and docs/datasets.md (leakage possible).
  * If the exact same image file is in two splits, only one copy is kept
    (test first, then val), so no test image is also trained on.

Usage (from the repo root):
    python scripts/merge_datasets.py                       # every source in data/raw/
    python scripts/merge_datasets.py --sources sard dfire  # just these
    python scripts/merge_datasets.py --link                # hard-link, don't copy (saves disk)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import yaml
from PIL import Image, ImageDraw
from tqdm import tqdm  # progress bars for the long loops

from check_dataset import file_md5

# ---------------------------------------------------------------------------
# Paths. Everything is relative to the repo, worked out from this file's
# location, so nothing depends on where the repo lives on your computer.
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "merged"
DATA_YAML = REPO_ROOT / "data.yaml"

# ---------------------------------------------------------------------------
# Unified classes. Named constants make the mapping tables below readable.
# ---------------------------------------------------------------------------
# There is one person class on purpose: no dataset we have labels lying people.
PERSON = 0
FIRE = 1
SMOKE = 2
WATER = 3
RUBBLE = 4
CLASS_NAMES = ["person", "fire", "smoke", "water", "rubble"]

SPLITS = ("train", "val", "test")
VAL_FRACTION = 0.15  # share of groups sent to val when a dataset has no val split
TEST_FRACTION = 0.15  # share of groups sent to test when a dataset has no splits at all
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Grey used to paint over regions we must not train on (see mask_regions below).
# 114 is the same grey YOLO uses for padding, so it looks "neutral" to the model.
MASK_FILL = (114, 114, 114)

# ---------------------------------------------------------------------------
# Label mapping tables, one per source. Tests in tests/ check these directly.
# ---------------------------------------------------------------------------

# VisDrone-DET categories: 0 ignored region, 1 pedestrian, 2 people, 3 bicycle,
# 4 car, 5 van, 6 truck, 7 tricycle, 8 awning-tricycle, 9 bus, 10 motor, 11 others.
# VisDrone defines "pedestrian" as standing/walking and "people" as any other
# pose. In practice most "people" boxes are riders on scooters and motorbikes.
VISDRONE_CLASS_MAP = {1: PERSON, 2: PERSON}
VISDRONE_IGNORED_REGION = 0

# SARD postures. Names are normalised (lower case, spaces/_/- removed) first.
SARD_CLASS_MAP = {
    "standing": PERSON,
    "walking": PERSON,
    "running": PERSON,
    "sitting": PERSON,
    "lying": PERSON,
    "laying": PERSON,  # common misspelling in hand-labelled data
    "notdefined": PERSON,  # posture unclear, but still a person
}

# D-Fire uses YOLO already: 0 = smoke, 1 = fire (per the D-Fire README).
# If previews look swapped, this is the line to check.
DFIRE_CLASS_MAP = {0: SMOKE, 1: FIRE}


# ---------------------------------------------------------------------------
# Small data containers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class YoloBox:
    """One box in YOLO format (all values normalised to 0..1)."""

    cls: int
    x: float  # box centre, as a fraction of image width
    y: float  # box centre, as a fraction of image height
    w: float
    h: float

    def to_line(self) -> str:
        return f"{self.cls} {self.x:.6f} {self.y:.6f} {self.w:.6f} {self.h:.6f}"


@dataclass
class Sample:
    """One image to write into the merged dataset."""

    image_path: Path  # where the original image is
    rel_path: str  # path inside the source folder (for the manifest)
    boxes: List[YoloBox]
    group: str  # which source video it came from (best guess)
    official_split: Optional[str]  # "train"/"val"/"test" if the dataset says so
    mask_regions: List[Tuple[float, float, float, float]] = field(default_factory=list)
    split: str = ""  # filled in by assign_splits()


@dataclass
class SourceStats:
    """Counts for one source, printed at the end and returned for tests."""

    source: str
    images: Counter = field(default_factory=Counter)  # split -> number of images
    boxes: Counter = field(default_factory=Counter)  # (split, class_id) -> boxes
    skipped: Counter = field(default_factory=Counter)  # reason -> count
    split_note: str = ""

    def print_summary(self) -> None:
        print(f"\n[{self.source}] done. {sum(self.images.values())} images written.")
        print(f"  split method: {self.split_note}")
        header = f"  {'class':<16}" + "".join(f"{s:>8}" for s in SPLITS) + f"{'total':>8}"
        print(header)
        for class_id, name in enumerate(CLASS_NAMES):
            per_split = [self.boxes[(s, class_id)] for s in SPLITS]
            if sum(per_split):
                print(f"  {name:<16}" + "".join(f"{n:>8}" for n in per_split) + f"{sum(per_split):>8}")
        print(f"  {'images':<16}" + "".join(f"{self.images[s]:>8}" for s in SPLITS)
              + f"{sum(self.images.values()):>8}")
        if self.skipped:
            print("  skipped / not used:")
            for reason, count in self.skipped.most_common():
                print(f"    {count:>7}  {reason}")


# ---------------------------------------------------------------------------
# Generic helpers shared by every source
# ---------------------------------------------------------------------------
def show_path(path: Path) -> str:
    """Print paths relative to the repo when possible (shorter, no user name)."""
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def source_exists(source: str, source_dir: Path) -> bool:
    """Every merge_* function calls this first."""
    if not source_dir.is_dir():
        print(f"\n[{source}] Source folder not found: {show_path(source_dir)}")
        print(f"  -> See docs/datasets.md for how to download it and where to put it. Skipping.")
        return False
    return True


def pixel_box_to_yolo(
    cls: int, x1: float, y1: float, x2: float, y2: float, img_w: int, img_h: int, min_size: float = 1.0
) -> Optional[YoloBox]:
    """Convert a pixel box (corners) to YOLO format.

    The box is clipped to the image first. Returns None if, after clipping,
    the box is narrower or shorter than `min_size` pixels (useless to train on).
    """
    x1, x2 = max(0.0, min(x1, x2)), min(float(img_w), max(x1, x2))
    y1, y2 = max(0.0, min(y1, y2)), min(float(img_h), max(y1, y2))
    if x2 - x1 < min_size or y2 - y1 < min_size:
        return None
    return YoloBox(
        cls=cls,
        x=(x1 + x2) / 2 / img_w,
        y=(y1 + y2) / 2 / img_h,
        w=(x2 - x1) / img_w,
        h=(y2 - y1) / img_h,
    )


def parse_yolo_line(line: str) -> Optional[Tuple[int, float, float, float, float]]:
    """Read '<cls> <x> <y> <w> <h>'. Returns None if the line is malformed."""
    parts = line.split()
    if len(parts) != 5:
        return None
    try:
        cls = int(float(parts[0]))
        x, y, w, h = (float(v) for v in parts[1:])
    except ValueError:
        return None
    return cls, x, y, w, h


def clip_normalised_box(cls: int, x: float, y: float, w: float, h: float) -> Optional[YoloBox]:
    """Clip an already-normalised YOLO box so it stays inside the image."""
    x1, y1 = max(0.0, x - w / 2), max(0.0, y - h / 2)
    x2, y2 = min(1.0, x + w / 2), min(1.0, y + h / 2)
    if x2 <= x1 or y2 <= y1:
        return None
    return YoloBox(cls, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)


def image_size(path: Path) -> Tuple[int, int]:
    """(width, height). PIL only reads the file header here, so it is fast."""
    with Image.open(path) as img:
        return img.size


def list_images(source_dir: Path, skip_dir_words: Tuple[str, ...] = ()) -> List[Path]:
    """All images under source_dir (any depth), sorted so runs are repeatable.

    skip_dir_words: skip any image whose folder path contains one of these
    words (e.g. HERIDAL ships small 'patches' we don't want).
    """
    images = []
    for path in source_dir.rglob("*"):
        if path.suffix.lower() not in IMAGE_EXTS or not path.is_file():
            continue
        # Zips made on a Mac contain '__MACOSX/' folders full of '._name.jpg'
        # metadata files. They are not images, so skip them.
        if path.name.startswith("._"):
            continue
        folders = [p.lower() for p in path.relative_to(source_dir).parts[:-1]]
        if "__macosx" in folders:
            continue
        if any(word in folder for word in skip_dir_words for folder in folders):
            continue
        images.append(path)
    return sorted(images)


# Folder names that usually hold images, and where the matching labels live.
IMAGE_DIR_NAMES = {"images", "jpegimages", "imgs", "img"}
LABEL_DIR_NAMES = ("labels", "annotations", "Annotations", "xml")


def build_stem_index(source_dir: Path, suffix: str) -> Dict[str, Path]:
    """Map file stem -> path for every `suffix` file, for a last-resort lookup.

    Stems that appear more than once are left out because we can't tell
    which one belongs to which image.
    """
    seen: Dict[str, Path] = {}
    duplicates = set()
    for path in source_dir.rglob(f"*{suffix}"):
        if path.name.startswith("._") or "__MACOSX" in path.parts:
            continue  # macOS zip junk, see list_images()
        key = path.stem.lower()
        if key in seen:
            duplicates.add(key)
        seen[key] = path
    for key in duplicates:
        seen.pop(key)
    return seen


def find_annotation(
    image_path: Path, source_dir: Path, suffix: str, stem_index: Dict[str, Path]
) -> Optional[Path]:
    """Find the label file for an image.

    Tries, in order: same folder (img.jpg -> img.xml); a sibling labels folder
    (.../images/img.jpg -> .../labels/img.txt); then a unique file name match
    anywhere in the source folder.
    """
    candidates = [image_path.with_suffix(suffix)]
    parts = image_path.relative_to(source_dir).parts
    for index, part in enumerate(parts[:-1]):
        if part.lower() in IMAGE_DIR_NAMES:
            for label_dir in LABEL_DIR_NAMES:
                swapped = list(parts)
                swapped[index] = label_dir
                candidates.append(source_dir.joinpath(*swapped).with_suffix(suffix))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return stem_index.get(image_path.stem.lower())


def detect_official_split(rel_path: Path) -> Optional[str]:
    """Read train/val/test from folder names, e.g. 'VisDrone2019-DET-val' -> 'val'.

    Looks at every folder in the path; the deepest match wins.
    """
    found = None
    for folder in rel_path.parts[:-1]:
        for token in re.split(r"[-_ .]+", folder.lower()):
            if token.endswith("images"):  # HERIDAL: 'trainImages', 'testImages'
                token = token[: -len("images")]
            if token in ("train", "training"):
                found = "train"
            elif token in ("val", "valid", "validation"):
                found = "val"
            elif token in ("test", "testing"):
                found = "test"
    return found


def guess_video_group(stem: str) -> str:
    """Guess the source video from a frame's file name by dropping the frame number.

    'DJI_0012_frame_0045' -> 'DJI_0012_frame'. A name that is only a number
    ('0001') gives itself back, i.e. one group per image.
    """
    return re.sub(r"[\W_]*\d+$", "", stem) or stem


def hash_fraction(*parts: str) -> float:
    """A repeatable number in [0, 1) from text. Same input -> same split, every run."""
    digest = hashlib.md5(":".join(parts).encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 16**8


def groups_look_usable(samples: List[Sample]) -> bool:
    """Sanity check for guessed video groups.

    If guessing produced very few groups, or one group holds most images, the
    file names probably don't encode the video, and splitting by group would
    dump a large share of the data into a single split. Then we fall back to
    per-image splitting.
    """
    if not samples:
        return True
    sizes = Counter(sample.group for sample in samples)
    return len(sizes) >= 5 and max(sizes.values()) <= 0.3 * len(samples)


def assign_splits(source: str, samples: List[Sample], groups_reliable: bool) -> str:
    """Give every sample a split. Returns a one-line note describing what was done.

    1. Keep the dataset's own split when it has one.
    2. If there is no val split, carve one out of train, whole groups at a time.
    3. Images with no official split are spread over train/val/test by group.
    """
    note_parts = []
    if not groups_reliable and not groups_look_usable(samples):
        for sample in samples:
            sample.group = sample.rel_path  # one group per image
        note_parts.append("source video NOT detectable from file names: split per image (leakage possible)")
    elif groups_reliable:
        note_parts.append("grouped by source video")
    else:
        note_parts.append("grouped by source video guessed from file names")

    has_official_val = any(s.official_split == "val" for s in samples)
    has_any_official = any(s.official_split for s in samples)
    if has_any_official:
        note_parts.append("kept the dataset's own splits")

    for sample in samples:
        if sample.official_split in ("val", "test"):
            sample.split = sample.official_split
        elif sample.official_split == "train":
            if not has_official_val and hash_fraction(source, "val", sample.group) < VAL_FRACTION:
                sample.split = "val"
            else:
                sample.split = "train"
        else:
            fraction = hash_fraction(source, sample.group)
            if fraction < TEST_FRACTION:
                sample.split = "test"
            elif fraction < TEST_FRACTION + VAL_FRACTION:
                sample.split = "val"
            else:
                sample.split = "train"

    if has_any_official and not has_official_val:
        note_parts.append(f"val carved from train ({VAL_FRACTION:.0%} of groups)")
    return "; ".join(note_parts)


def drop_cross_split_duplicates(samples: List[Sample], stats: SourceStats) -> List[Sample]:
    """If identical image files are in several splits, keep only the test (else val) copies."""
    by_size: Dict[int, List[Sample]] = {}
    for sample in samples:
        by_size.setdefault(sample.image_path.stat().st_size, []).append(sample)
    by_hash: Dict[str, List[Sample]] = {}
    for same_size in by_size.values():
        if len(same_size) > 1:  # only files of equal size can be identical
            for sample in same_size:
                by_hash.setdefault(file_md5(sample.image_path), []).append(sample)

    dropped = set()
    for copies in by_hash.values():
        keep = max((s.split for s in copies), key=SPLITS.index)
        dropped.update(s.rel_path for s in copies if s.split != keep)
    if dropped:
        stats.skipped["identical image already in test or val"] += len(dropped)
    return [s for s in samples if s.rel_path not in dropped]


def remove_previous_outputs(source: str, out_dir: Path) -> None:
    """Delete this source's files from an earlier run (only files named '<source>__*')."""
    for kind in ("images", "labels"):
        for split in SPLITS:
            folder = out_dir / kind / split
            if folder.is_dir():
                for old in folder.glob(f"{source}__*"):
                    old.unlink()


def write_samples(
    source: str, samples: List[Sample], out_dir: Path, stats: SourceStats, link: bool, mask: bool
) -> None:
    """Copy (or hard-link) images and write YOLO label files + a manifest CSV."""
    remove_previous_outputs(source, out_dir)
    for kind in ("images", "labels"):
        for split in SPLITS:
            (out_dir / kind / split).mkdir(parents=True, exist_ok=True)
    (out_dir / "manifests").mkdir(parents=True, exist_ok=True)

    used_names = set()
    manifest_rows = []
    for sample in tqdm(samples, desc=f"[{source}] writing", unit="img"):
        # Output name: '<source>__<original name>'. The prefix tells check_dataset.py
        # which source a file came from and keeps names from clashing between sources.
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", sample.image_path.stem)
        name = f"{source}__{stem}"
        if name.lower() in used_names:  # same file name in two sub-folders
            name += "_" + hashlib.md5(sample.rel_path.encode()).hexdigest()[:6]
        used_names.add(name.lower())

        needs_mask = mask and bool(sample.mask_regions)
        suffix = ".jpg" if needs_mask else sample.image_path.suffix.lower()
        image_out = out_dir / "images" / sample.split / f"{name}{suffix}"
        label_out = out_dir / "labels" / sample.split / f"{name}.txt"

        if needs_mask:
            # Paint over regions we must not learn from, then save a new JPEG.
            with Image.open(sample.image_path) as img:
                img = img.convert("RGB")
                draw = ImageDraw.Draw(img)
                for x1, y1, x2, y2 in sample.mask_regions:
                    draw.rectangle([x1, y1, x2, y2], fill=MASK_FILL)
                img.save(image_out, quality=95)
        elif link:
            try:
                os.link(sample.image_path, image_out)  # no extra disk space
            except OSError:
                shutil.copy2(sample.image_path, image_out)  # e.g. different drive
        else:
            shutil.copy2(sample.image_path, image_out)

        # An empty label file means "no objects in this image" (a useful negative).
        label_out.write_text("".join(box.to_line() + "\n" for box in sample.boxes), encoding="utf-8")

        stats.images[sample.split] += 1
        for box in sample.boxes:
            stats.boxes[(sample.split, box.cls)] += 1
        manifest_rows.append(
            [image_out.name, sample.split, sample.group, sample.rel_path, len(sample.boxes), len(sample.mask_regions)]
        )

    with open(out_dir / "manifests" / f"{source}.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["output_image", "split", "group", "source_path", "boxes", "masked_regions"])
        writer.writerows(manifest_rows)


def finish_source(
    source: str,
    samples: List[Sample],
    out_dir: Path,
    stats: SourceStats,
    groups_reliable: bool,
    link: bool,
    mask: bool,
) -> SourceStats:
    """Shared last steps for every source: split, write, print."""
    if not samples:
        print(f"\n[{source}] No usable images found. Check the folder layout in docs/datasets.md.")
        stats.print_summary()
        return stats
    stats.split_note = assign_splits(source, samples, groups_reliable)
    samples = drop_cross_split_duplicates(samples, stats)
    write_samples(source, samples, out_dir, stats, link, mask)
    stats.print_summary()
    return stats


def parse_voc_xml(xml_path: Path) -> Tuple[int, int, List[Tuple[str, float, float, float, float]]]:
    """Read a Pascal VOC / LabelImg .xml file.

    Returns (width, height, [(label_name, xmin, ymin, xmax, ymax), ...]).
    Width/height are 0 if the file doesn't say.
    """
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    width = int(float(size.findtext("width", "0"))) if size is not None else 0
    height = int(float(size.findtext("height", "0"))) if size is not None else 0
    objects = []
    for obj in root.iter("object"):
        name = (obj.findtext("name") or "").strip()
        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue
        coords = [float(bndbox.findtext(tag, "nan")) for tag in ("xmin", "ymin", "xmax", "ymax")]
        objects.append((name, *coords))
    return width, height, objects


# ---------------------------------------------------------------------------
# VisDrone-DET
# ---------------------------------------------------------------------------
def parse_visdrone_line(line: str, img_w: int, img_h: int) -> Tuple[str, object]:
    """Read one VisDrone annotation line.

    Format: left,top,width,height,score,category,truncation,occlusion (pixels).
    Returns one of:
        ("box", YoloBox)                  a person we keep
        ("ignore", (x1, y1, x2, y2))      an 'ignored region' to paint over
        ("skip", reason)                  anything else
    """
    fields = [f for f in line.strip().split(",") if f != ""]
    if len(fields) < 6:
        return ("skip", "malformed VisDrone line")
    try:
        left, top, width, height = (float(v) for v in fields[:4])
        category = int(fields[5])
    except ValueError:
        return ("skip", "malformed VisDrone line")

    if category == VISDRONE_IGNORED_REGION:
        # Ignored regions are crowded areas nobody labelled. They may contain
        # people, so we paint them grey instead of treating them as background.
        return ("ignore", (left, top, left + width, top + height))
    if category not in VISDRONE_CLASS_MAP:
        return ("skip", f"VisDrone category {category} (not a person class)")
    box = pixel_box_to_yolo(VISDRONE_CLASS_MAP[category], left, top, left + width, top + height, img_w, img_h)
    if box is None:
        return ("skip", "box too small or outside image")
    return ("box", box)


def merge_visdrone(source_dir: Path, out_dir: Path, link: bool = False, mask: bool = True) -> Optional[SourceStats]:
    """VisDrone-DET: pedestrian and people -> person.

    Expected: <source>/VisDrone2019-DET-{train,val,test-dev}/{images,annotations}/
    File names look like '0000072_02834_d_0000005.jpg': the first number is the
    video sequence, so we can group frames by video reliably.
    """
    source = "visdrone"
    if not source_exists(source, source_dir):
        return None
    stats = SourceStats(source)
    stem_index = build_stem_index(source_dir, ".txt")
    samples = []
    for image_path in tqdm(list_images(source_dir), desc=f"[{source}] reading", unit="img"):
        rel = image_path.relative_to(source_dir)
        annotation = find_annotation(image_path, source_dir, ".txt", stem_index)
        if annotation is None:
            stats.skipped["image without annotation (e.g. test-challenge)"] += 1
            continue
        img_w, img_h = image_size(image_path)
        boxes, regions = [], []
        for line in annotation.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            kind, payload = parse_visdrone_line(line, img_w, img_h)
            if kind == "box":
                boxes.append(payload)
            elif kind == "ignore":
                regions.append(payload)
                stats.skipped["ignored region (painted grey)" if mask else "ignored region"] += 1
            else:
                stats.skipped[payload] += 1
        samples.append(
            Sample(image_path, rel.as_posix(), boxes, image_path.stem.split("_")[0],
                   detect_official_split(rel), regions)
        )
    move_shared_groups_to_train(samples, stats)
    return finish_source(source, samples, out_dir, stats, groups_reliable=True, link=link, mask=mask)


def move_shared_groups_to_train(samples: List[Sample], stats: SourceStats) -> None:
    """VisDrone's official val shares some video sequences with train (same flight,
    same scene). Move those val/test frames into train so val scores aren't inflated."""
    train_groups = {s.group for s in samples if s.official_split == "train"}
    for sample in samples:
        if sample.official_split in ("val", "test") and sample.group in train_groups:
            stats.skipped[f"{sample.official_split} frame moved to train (sequence also in train)"] += 1
            sample.official_split = "train"


# ---------------------------------------------------------------------------
# SARD
# ---------------------------------------------------------------------------
def normalise_label_name(name: str) -> str:
    """'Not Defined', 'not_defined', 'NotDefined' -> 'notdefined'."""
    return re.sub(r"[\s_\-]+", "", name.strip().lower())


def map_sard_label(name: str) -> Tuple[Optional[int], Optional[str]]:
    """Return (class_id, None) for a kept label, or (None, reason) for a skipped one."""
    key = normalise_label_name(name)
    if key in SARD_CLASS_MAP:
        return SARD_CLASS_MAP[key], None
    return None, f"SARD unrecognised label '{name}'"


def load_yolo_class_names(source_dir: Path) -> Optional[List[str]]:
    """Find class names for a YOLO-format copy: classes.txt / obj.names / data.yaml."""
    for pattern in ("classes.txt", "obj.names", "*.names"):
        for path in sorted(source_dir.rglob(pattern)):
            names = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if names:
                return names
    for path in sorted(source_dir.rglob("*.yaml")):
        content = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        names = content.get("names") if isinstance(content, dict) else None
        if isinstance(names, dict):
            return [names[k] for k in sorted(names)]
        if isinstance(names, list):
            return names
    return None


def merge_sard(source_dir: Path, out_dir: Path, link: bool = False, mask: bool = True) -> Optional[SourceStats]:
    """SARD: every posture -> person. Boxes with an unrecognised label are painted grey.

    Reads LabelImg Pascal VOC .xml (the original release). Also reads YOLO
    .txt if a classes.txt / data.yaml with the posture names is present.
    """
    source = "sard"
    if not source_exists(source, source_dir):
        return None
    stats = SourceStats(source)
    xml_index = build_stem_index(source_dir, ".xml")
    txt_index = build_stem_index(source_dir, ".txt")
    yolo_names = load_yolo_class_names(source_dir)
    samples = []

    for image_path in tqdm(list_images(source_dir), desc=f"[{source}] reading", unit="img"):
        rel = image_path.relative_to(source_dir)
        boxes, regions = [], []
        xml_path = find_annotation(image_path, source_dir, ".xml", xml_index)
        txt_path = None if xml_path else find_annotation(image_path, source_dir, ".txt", txt_index)

        if xml_path:
            width, height, objects = parse_voc_xml(xml_path)
            if not width or not height:
                width, height = image_size(image_path)
            pixel_boxes = [(name, x1, y1, x2, y2) for name, x1, y1, x2, y2 in objects]
        elif txt_path and yolo_names:
            width, height = image_size(image_path)
            pixel_boxes = []
            for line in txt_path.read_text(encoding="utf-8").splitlines():
                parsed = parse_yolo_line(line)
                if parsed is None or not 0 <= parsed[0] < len(yolo_names):
                    if line.strip():
                        stats.skipped["malformed or unknown YOLO line"] += 1
                    continue
                cls, x, y, w, h = parsed
                pixel_boxes.append((yolo_names[cls], (x - w / 2) * width, (y - h / 2) * height,
                                    (x + w / 2) * width, (y + h / 2) * height))
        elif txt_path:
            stats.skipped["YOLO label but no classes.txt/data.yaml to name the classes"] += 1
            continue
        else:
            stats.skipped["image without annotation"] += 1
            continue

        for name, x1, y1, x2, y2 in pixel_boxes:
            class_id, reason = map_sard_label(name)
            if class_id is None:
                stats.skipped[reason] += 1
                regions.append((x1, y1, x2, y2))  # a real person we don't label: hide it
                continue
            box = pixel_box_to_yolo(class_id, x1, y1, x2, y2, width, height)
            if box is None:
                stats.skipped["box too small or outside image"] += 1
            else:
                boxes.append(box)

        samples.append(
            Sample(image_path, rel.as_posix(), boxes, guess_video_group(image_path.stem),
                   detect_official_split(rel), regions)
        )
    return finish_source(source, samples, out_dir, stats, groups_reliable=False, link=link, mask=mask)


# ---------------------------------------------------------------------------
# HERIDAL
# ---------------------------------------------------------------------------
def map_heridal_label(name: str) -> int:
    """HERIDAL only labels people (names vary: 'human', 'person', ...). All -> person."""
    return PERSON


def read_voc_imagesets(source_dir: Path) -> Dict[str, str]:
    """Read Pascal VOC split lists: ImageSets/Main/{train,val,test}.txt.

    Returns {image_id_lowercase: split}. Empty if the dataset has no such lists.
    ('trainval.txt' is just train + val, so it is not read.)
    """
    splits: Dict[str, str] = {}
    for main_dir in source_dir.rglob("Main"):
        if main_dir.parent.name != "ImageSets" or "__MACOSX" in main_dir.parts:
            continue
        for split in SPLITS:
            list_file = main_dir / f"{split}.txt"
            if list_file.is_file():
                for line in list_file.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        splits[line.split()[0].lower()] = split
    return splits


def merge_heridal(source_dir: Path, out_dir: Path, link: bool = False, mask: bool = True) -> Optional[SourceStats]:
    """HERIDAL: every person -> person.

    Two layouts are understood:
      * original: <source>/trainImages/ and <source>/testImages/ (.jpg + .xml)
      * VOC repack (e.g. 'heridal_keras_retinanet_voc'): JPEGImages/, Annotations/
        and ImageSets/Main/{train,val,test}.txt. Those lists define the splits;
        images not in any list are skipped.
    The 'patches' folders (small 81x81 crops) are skipped.
    Images with no boxes are left out: some of them visibly contain people.
    Images are separate stills, so each image is its own group.
    """
    source = "heridal"
    if not source_exists(source, source_dir):
        return None
    stats = SourceStats(source)
    xml_index = build_stem_index(source_dir, ".xml")
    imagesets = read_voc_imagesets(source_dir)
    samples = []
    for image_path in tqdm(list_images(source_dir, skip_dir_words=("patch",)), desc=f"[{source}] reading", unit="img"):
        rel = image_path.relative_to(source_dir)
        if imagesets:
            official_split = imagesets.get(image_path.stem.lower())
            if official_split is None:
                stats.skipped["image not in any ImageSets split list"] += 1
                continue
        else:
            official_split = detect_official_split(rel)
        xml_path = find_annotation(image_path, source_dir, ".xml", xml_index)
        if xml_path is None:
            stats.skipped["image without annotation"] += 1
            continue
        width, height, objects = parse_voc_xml(xml_path)
        if not width or not height:
            width, height = image_size(image_path)
        boxes = []
        for name, x1, y1, x2, y2 in objects:
            box = pixel_box_to_yolo(map_heridal_label(name), x1, y1, x2, y2, width, height)
            if box is None:
                stats.skipped["box too small or outside image"] += 1
            else:
                boxes.append(box)
        if not boxes:
            stats.skipped["no boxes (may contain unlabelled people)"] += 1
            continue
        samples.append(Sample(image_path, rel.as_posix(), boxes, rel.as_posix(), official_split))
    return finish_source(source, samples, out_dir, stats, groups_reliable=True, link=link, mask=mask)


# ---------------------------------------------------------------------------
# D-Fire
# ---------------------------------------------------------------------------
def remap_dfire_line(line: str) -> Tuple[Optional[YoloBox], Optional[str]]:
    """D-Fire is already YOLO format; only the class id changes (0 smoke, 1 fire)."""
    parsed = parse_yolo_line(line)
    if parsed is None:
        return None, "malformed YOLO line"
    cls, x, y, w, h = parsed
    if cls not in DFIRE_CLASS_MAP:
        return None, f"D-Fire unknown class id {cls}"
    box = clip_normalised_box(DFIRE_CLASS_MAP[cls], x, y, w, h)
    if box is None:
        return None, "box outside image"
    return box, None


def merge_dfire(source_dir: Path, out_dir: Path, link: bool = False, mask: bool = True) -> Optional[SourceStats]:
    """D-Fire: fire -> 1, smoke -> 2. Images with empty labels are kept as negatives.

    Expected: <source>/{train,test}/{images,labels}/
    """
    source = "dfire"
    if not source_exists(source, source_dir):
        return None
    stats = SourceStats(source)
    txt_index = build_stem_index(source_dir, ".txt")
    people_dir = source_dir.parent / "dfire_people"  # optional, see scripts/autolabel_people.py
    samples = []
    for image_path in tqdm(list_images(source_dir), desc=f"[{source}] reading", unit="img"):
        rel = image_path.relative_to(source_dir)
        label_path = find_annotation(image_path, source_dir, ".txt", txt_index)
        if label_path is None:
            stats.skipped["image without label file"] += 1
            continue
        boxes = []
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            box, reason = remap_dfire_line(line)
            if box is None:
                stats.skipped[reason] += 1
            else:
                boxes.append(box)
        # Machine-made person labels from scripts/autolabel_people.py, if it was run.
        people_file = people_dir / f"{image_path.stem}.txt"
        if people_file.is_file():
            for line in people_file.read_text(encoding="utf-8").splitlines():
                parsed = parse_yolo_line(line)
                box = clip_normalised_box(PERSON, *parsed[1:]) if parsed else None
                if box is not None:
                    boxes.append(box)
                    stats.skipped["person box added by autolabel_people.py (machine label)"] += 1
        samples.append(
            Sample(image_path, rel.as_posix(), boxes, guess_video_group(image_path.stem), detect_official_split(rel))
        )
    return finish_source(source, samples, out_dir, stats, groups_reliable=False, link=link, mask=mask)


# ---------------------------------------------------------------------------
# Stubs: not implemented yet
# ---------------------------------------------------------------------------
# DRespNeT class names (normalised, see normalise_label_name) -> our classes.
# Team choice (change here): only the plain 'rubble' class counts as rubble for now;
# its debris-level classes are left out until the team decides. Its people classes
# feed 'person', so those people aren't taught as background. Every other class is
# dropped, and the merge printout lists each dropped name so you can check the table.
DRESPNET_CLASS_MAP = {
    "rubble": RUBBLE,
    "civilian": PERSON,
    "civilians": PERSON,
    "person": PERSON,
    "people": PERSON,
    "rescuepersonnel": PERSON,
    "rescuer": PERSON,
    "rescuers": PERSON,
}


def polygon_line_to_box(line: str) -> Optional[Tuple[int, YoloBox]]:
    """Read one YOLOv8-seg line '<cls> x1 y1 ... xn yn' (normalised) as (source_cls, box).

    The box is the polygon's min/max extent. A plain 5-value box line is also accepted.
    The returned box keeps the SOURCE class id; the caller maps it.
    """
    parts = line.split()
    try:
        cls = int(float(parts[0]))
        values = [float(v) for v in parts[1:]]
    except (ValueError, IndexError):
        return None
    if len(values) == 4:
        box = clip_normalised_box(cls, *values)
    elif len(values) >= 6 and len(values) % 2 == 0:
        xs, ys = values[0::2], values[1::2]
        x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
        box = clip_normalised_box(cls, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
    else:
        return None
    return None if box is None else (cls, box)


def merge_drespnet(source_dir: Path, out_dir: Path, link: bool = False, mask: bool = True) -> Optional[SourceStats]:
    """DRespNeT (YOLOv8 instance-segmentation export) -> rubble, plus people.

    LICENCE NOT SETTLED: the authors ask to be contacted before use. Don't put the
    data in data/raw/drespnet/ until they have replied (see docs/datasets.md).

    Expected: the Roboflow-style export, i.e. <source>/{train,valid,test}/{images,labels}/
    plus a data.yaml listing the class names. Polygons become boxes.
    """
    source = "drespnet"
    if not source_exists(source, source_dir):
        return None
    stats = SourceStats(source)
    names = load_yolo_class_names(source_dir)
    if not names:
        print(f"\n[{source}] No data.yaml / classes.txt with class names found. Skipping.")
        return None
    txt_index = build_stem_index(source_dir, ".txt")
    samples = []
    for image_path in tqdm(list_images(source_dir), desc=f"[{source}] reading", unit="img"):
        rel = image_path.relative_to(source_dir)
        label_path = find_annotation(image_path, source_dir, ".txt", txt_index)
        if label_path is None:
            stats.skipped["image without label file"] += 1
            continue
        boxes = []
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parsed = polygon_line_to_box(line)
            if parsed is None or not 0 <= parsed[0] < len(names):
                stats.skipped["malformed or unknown line"] += 1
                continue
            source_cls, box = parsed
            ours = DRESPNET_CLASS_MAP.get(normalise_label_name(str(names[source_cls])))
            if ours is None:
                stats.skipped[f"DRespNeT '{names[source_cls]}' (not mapped)"] += 1
                continue
            boxes.append(YoloBox(ours, box.x, box.y, box.w, box.h))
        samples.append(
            Sample(image_path, rel.as_posix(), boxes, guess_video_group(image_path.stem), detect_official_split(rel))
        )
    return finish_source(source, samples, out_dir, stats, groups_reliable=False, link=link, mask=mask)


# FloodNet mask pixel values: 0 background, 1 building-flooded, 2 building-non-flooded,
# 3 road-flooded, 4 road-non-flooded, 5 water, 6 tree, 7 vehicle, 8 pool, 9 grass.
# Team choice (change here): open water and flooded roads are the hazard a responder
# needs to see. Flooded buildings are labelled as buildings, and pools are not a hazard.
FLOODNET_WATER_IDS = (3, 5)
# Regions smaller than this share of the image are dropped (puddles, mask noise).
FLOODNET_MIN_AREA_FRACTION = 0.001


def water_boxes_from_mask(mask, water_ids=FLOODNET_WATER_IDS, min_area_fraction=FLOODNET_MIN_AREA_FRACTION) -> List[YoloBox]:
    """One box per connected water region in a FloodNet label mask (a 2-D array of class ids).

    shortcut: a box around a river or lake can fill the frame; if water scores stay
    weak, switch water to a segmentation model instead of boxes.
    """
    import cv2  # only this source needs OpenCV
    import numpy as np

    mask = np.asarray(mask)
    height, width = mask.shape[:2]
    water = np.isin(mask, water_ids).astype(np.uint8)
    count, _, region_stats, _ = cv2.connectedComponentsWithStats(water, connectivity=8)
    boxes = []
    for left, top, w, h, area in region_stats[1:count]:  # row 0 is the background
        if area < min_area_fraction * width * height:
            continue
        box = pixel_box_to_yolo(WATER, left, top, left + w, top + h, width, height)
        if box is not None:
            boxes.append(box)
    return boxes


def merge_floodnet(source_dir: Path, out_dir: Path, link: bool = False, mask: bool = True) -> Optional[SourceStats]:
    """FloodNet Supervised v1.0 -> water (class 3), from its segmentation masks.

    Expected: <source>/{train,val,test}/{train,val,test}-org-img/<id>.jpg
              <source>/{train,val,test}/{train,val,test}-label-img/<id>_lab.png
    Images with no mask are skipped. Official splits are kept.
    """
    source = "floodnet"
    if not source_exists(source, source_dir):
        return None
    stats = SourceStats(source)
    mask_index = build_stem_index(source_dir, ".png")  # keys like '10165_lab'
    samples = []
    for image_path in tqdm(list_images(source_dir, skip_dir_words=("label",)), desc=f"[{source}] reading", unit="img"):
        rel = image_path.relative_to(source_dir)
        mask_path = mask_index.get(f"{image_path.stem.lower()}_lab")
        if mask_path is None:
            stats.skipped["image without label mask"] += 1
            continue
        with Image.open(mask_path) as mask_image:
            boxes = water_boxes_from_mask(mask_image)
        if not boxes:
            stats.skipped["image with no water region (kept as negative)"] += 1
        samples.append(
            Sample(image_path, rel.as_posix(), boxes, guess_video_group(image_path.stem), detect_official_split(rel))
        )
    return finish_source(source, samples, out_dir, stats, groups_reliable=False, link=link, mask=mask)


# Name used on the command line and as the folder name under data/raw/.
SOURCES: Dict[str, Callable[..., Optional[SourceStats]]] = {
    "visdrone": merge_visdrone,
    "sard": merge_sard,
    "heridal": merge_heridal,
    "dfire": merge_dfire,
    "drespnet": merge_drespnet,
    "floodnet": merge_floodnet,
}


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def load_class_names(data_yaml: Path) -> List[str]:
    """Read the class list from data.yaml."""
    content = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names = content["names"]
    return [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)


def write_output_data_yaml(out_dir: Path) -> None:
    """Write data/merged/data.yaml so the folder works on its own (e.g. zipped to Colab).

    No 'path:' key, so Ultralytics resolves paths relative to this file.
    """
    content = {
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": dict(enumerate(CLASS_NAMES)),
    }
    text = "# Auto-generated by scripts/merge_datasets.py. Paths are relative to this file.\n"
    text += yaml.safe_dump(content, sort_keys=False)
    (out_dir / "data.yaml").write_text(text, encoding="utf-8")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Merge drone datasets into one YOLO dataset (5 classes).")
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW_DIR,
                        help="Folder holding one sub-folder per dataset (default: data/raw)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR,
                        help="Output folder for the merged dataset (default: data/merged)")
    parser.add_argument("--sources", nargs="+", choices=sorted(SOURCES), default=list(SOURCES),
                        help="Which datasets to merge (default: all)")
    parser.add_argument("--link", action="store_true",
                        help="Hard-link images instead of copying (saves disk; same drive only)")
    parser.add_argument("--no-mask", action="store_true",
                        help="Don't paint over ignored regions / skipped people (not recommended)")
    args = parser.parse_args(argv)

    # Refuse to run if data.yaml and this script disagree about the classes.
    yaml_names = load_class_names(DATA_YAML)
    if yaml_names != CLASS_NAMES:
        print(f"ERROR: data.yaml classes {yaml_names} != script classes {CLASS_NAMES}. Fix one of them.")
        return 1

    print(f"Raw data:  {show_path(args.raw)}\nOutput:    {show_path(args.out)}")
    args.out.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in args.sources:
        results[name] = SOURCES[name](args.raw / name, args.out, link=args.link, mask=not args.no_mask)
    write_output_data_yaml(args.out)

    merged = [name for name, stats in results.items() if stats is not None]
    missing = [name for name, stats in results.items() if stats is None]
    print("\n=== Summary ===")
    print(f"Merged:      {', '.join(merged) or 'none'}")
    print(f"Not merged:  {', '.join(missing) or 'none'} (missing folder or TODO stub)")
    if merged:
        print("Next: python scripts/check_dataset.py --preview 20")
    return 0


if __name__ == "__main__":
    sys.exit(main())
