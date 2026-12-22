"""Tests for scripts/check_dataset.py: it must catch each kind of broken dataset."""

import csv
from pathlib import Path

import pytest

import check_dataset as cd

NUM_CLASSES = 6
GOOD_LINE = "0 0.5 0.5 0.2 0.2\n"


@pytest.fixture
def dataset(tmp_path, make_image, write_text):
    """A small valid dataset: one image + label per split. Returns a helper to add files."""
    root = tmp_path / "merged"

    def add(split: str, name: str, label: str = GOOD_LINE, image: bool = True, label_file: bool = True):
        if image:
            make_image(root / "images" / split / f"{name}.jpg", 32, 32)
        if label_file:
            write_text(root / "labels" / split / f"{name}.txt", label)

    for split in cd.SPLITS:
        add(split, f"sard__{split}_1")
    add("train", "dfire__fire_1", "2 0.5 0.5 0.4 0.4\n3 0.2 0.2 0.1 0.1\n")
    add("train", "dfire__empty_1", "")  # an empty label file is allowed
    return root, add


# ---------------------------------------------------------------------------
# Single-line checks
# ---------------------------------------------------------------------------
def test_good_line_passes():
    assert cd.check_label_line("5 0.5 0.5 1.0 1.0", NUM_CLASSES) == (5, None)


@pytest.mark.parametrize("line, message", [
    ("6 0.5 0.5 0.2 0.2", "outside 0..5"),  # class id too high
    ("-1 0.5 0.5 0.2 0.2", "outside 0..5"),  # negative class id
    ("1.5 0.5 0.5 0.2 0.2", "whole number"),
    ("0 0.5 0.5 0.2", "expected 5 values"),  # missing a value
    ("0 0.5 0.5 0.2 0.2 0.9", "expected 5 values"),  # segmentation-style extra values
    ("0 a 0.5 0.2 0.2", "non-numeric"),
    ("0 250 120 40 60", "not normalised"),  # pixel coordinates
    ("0 0.5 0.5 0 0.2", "zero width"),
    ("0 0.95 0.5 0.2 0.2", "outside the image"),  # right edge at 1.05
    ("0 0.5 0.05 0.2 0.2", "outside the image"),  # top edge at -0.05
])
def test_bad_lines_are_rejected(line, message):
    class_id, error = cd.check_label_line(line, NUM_CLASSES)
    assert class_id is None
    assert message in error


# ---------------------------------------------------------------------------
# Whole-dataset checks
# ---------------------------------------------------------------------------
def test_valid_dataset_passes_and_counts(dataset):
    root, _ = dataset
    report = cd.run_checks(root, NUM_CLASSES)
    assert report.errors == []
    assert report.images == {"train": 3, "val": 1, "test": 1}
    assert report.empty_images["train"] == 1
    assert report.boxes[("train", 2)] == 1  # fire
    assert report.source_images[("dfire", "train")] == 2
    assert report.source_boxes[("sard", 0)] == 3


def test_label_without_image(dataset):
    root, add = dataset
    add("train", "sard__orphan", image=False)
    errors = cd.run_checks(root, NUM_CLASSES).errors
    assert any("label file has no image: sard__orphan.txt" in e for e in errors)


def test_image_without_label(dataset):
    root, add = dataset
    add("val", "sard__unlabelled", label_file=False)
    errors = cd.run_checks(root, NUM_CLASSES).errors
    assert any("image has no label file: sard__unlabelled.jpg" in e for e in errors)


def test_bad_class_id_in_file_is_reported_with_line_number(dataset):
    root, add = dataset
    add("test", "sard__bad", GOOD_LINE + "9 0.5 0.5 0.1 0.1\n")
    errors = cd.run_checks(root, NUM_CLASSES).errors
    assert any("sard__bad.txt line 2" in e and "class id 9" in e for e in errors)


def test_duplicate_image_names(dataset, make_image):
    root, _ = dataset
    make_image(root / "images" / "train" / "sard__train_1.png", 32, 32)  # same stem as the .jpg
    errors = cd.run_checks(root, NUM_CLASSES).errors
    assert any("two images named 'sard__train_1'" in e for e in errors)


def test_corrupt_image_is_caught_with_verify(dataset, write_text):
    root, _ = dataset
    write_text(root / "images" / "train" / "sard__broken.jpg", "this is not a jpeg")
    write_text(root / "labels" / "train" / "sard__broken.txt", GOOD_LINE)
    assert cd.run_checks(root, NUM_CLASSES).errors == []  # not opened by default
    errors = cd.run_checks(root, NUM_CLASSES, verify_images=True).errors
    assert any("unreadable image sard__broken.jpg" in e for e in errors)


def test_video_split_leakage_is_reported(dataset):
    root, _ = dataset
    (root / "manifests").mkdir()
    with open(root / "manifests" / "sard.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["output_image", "split", "group", "source_path", "boxes", "masked_regions"])
        writer.writerow(["sard__a.jpg", "train", "clipA", "a.jpg", 1, 0])
        writer.writerow(["sard__b.jpg", "test", "clipA", "b.jpg", 1, 0])  # same video, other split
        writer.writerow(["sard__c.jpg", "train", "clipB", "c.jpg", 1, 0])
    errors = cd.run_checks(root, NUM_CLASSES).errors
    assert len(errors) == 1
    assert "'clipA'" in errors[0]


def test_identical_image_in_two_splits_is_reported(dataset, make_image, write_text):
    root, _ = dataset
    # Same pixels saved twice -> identical bytes, one in train and one in test.
    make_image(root / "images" / "train" / "heridal__a.jpg", 16, 16, (1, 2, 3))
    make_image(root / "images" / "test" / "heridal__a_copy.jpg", 16, 16, (1, 2, 3))
    write_text(root / "labels" / "train" / "heridal__a.txt", GOOD_LINE)
    write_text(root / "labels" / "test" / "heridal__a_copy.txt", GOOD_LINE)
    assert cd.run_checks(root, NUM_CLASSES).errors == []  # off by default
    errors = cd.run_checks(root, NUM_CLASSES, find_duplicates=True).errors
    assert any("heridal__a.jpg" in e and "heridal__a_copy.jpg" in e for e in errors)


def test_missing_dataset_folder(tmp_path):
    errors = cd.run_checks(tmp_path / "nothing_here", NUM_CLASSES).errors
    assert "Run scripts/merge_datasets.py first" in errors[0]


# ---------------------------------------------------------------------------
# Command line and previews
# ---------------------------------------------------------------------------
def test_main_exit_codes(dataset, tmp_path):
    root, add = dataset
    yaml_path = Path(cd.DEFAULT_DATA_YAML)
    assert cd.main(["--data", str(root), "--data-yaml", str(yaml_path)]) == 0
    add("train", "sard__bad", "7 0.5 0.5 0.1 0.1\n")
    assert cd.main(["--data", str(root), "--data-yaml", str(yaml_path)]) == 1


def test_preview_writes_images(dataset, tmp_path):
    root, _ = dataset
    report = cd.run_checks(root, NUM_CLASSES)
    written = cd.make_previews(report, 3, tmp_path / "preview", ["c0", "c1", "c2", "c3", "c4", "c5"])
    assert len(written) == 3
    assert all(path.is_file() for path in written)
