"""Tests for scripts/merge_datasets.py using tiny fake datasets.

Each test builds a fake source folder in pytest's temporary directory
(`tmp_path`), runs one merge function, and checks the YOLO labels it wrote.
No real dataset is needed.
"""

import csv
from pathlib import Path

import pytest
from PIL import Image

import merge_datasets as md
from merge_datasets import FIRE, PERSON, SMOKE


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def read_labels(path: Path):
    """Read a YOLO label file into [(class_id, x, y, w, h), ...]."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        cls, *coords = line.split()
        rows.append((int(cls), *(float(c) for c in coords)))
    return rows


def voc_xml(width, height, objects):
    """Build a minimal Pascal VOC / LabelImg XML string.

    objects: [(name, xmin, ymin, xmax, ymax), ...]
    """
    parts = [f"<annotation><size><width>{width}</width><height>{height}</height><depth>3</depth></size>"]
    for name, x1, y1, x2, y2 in objects:
        parts.append(
            f"<object><name>{name}</name><bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin>"
            f"<xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox></object>"
        )
    parts.append("</annotation>")
    return "".join(parts)


def only_file(folder: Path, pattern: str = "*") -> Path:
    files = sorted(folder.glob(pattern))
    assert len(files) == 1, f"expected one file in {folder}, found {files}"
    return files[0]


def all_label_files(out: Path):
    return sorted((out / "labels").rglob("*.txt"))


def manifest_rows(out: Path, source: str):
    with open(out / "manifests" / f"{source}.csv", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


# ---------------------------------------------------------------------------
# General
# ---------------------------------------------------------------------------
def test_class_names_match_data_yaml():
    """The script's class constants and data.yaml must never drift apart."""
    assert md.load_class_names(md.DATA_YAML) == md.CLASS_NAMES


def test_pixel_box_to_yolo_converts_and_clips():
    box = md.pixel_box_to_yolo(0, 10, 10, 30, 20, img_w=100, img_h=50)
    assert box == md.YoloBox(0, 0.2, 0.3, 0.2, 0.2)
    # Half outside the right edge: clipped to the image.
    clipped = md.pixel_box_to_yolo(0, 90, 0, 120, 10, img_w=100, img_h=50)
    assert clipped.x + clipped.w / 2 == pytest.approx(1.0)
    # Completely outside: dropped.
    assert md.pixel_box_to_yolo(0, 150, 0, 160, 10, img_w=100, img_h=50) is None


@pytest.mark.parametrize("folder, expected", [
    ("VisDrone2019-DET-train/images/a.jpg", "train"),
    ("VisDrone2019-DET-val/images/a.jpg", "val"),
    ("VisDrone2019-DET-test-dev/images/a.jpg", "test"),
    ("trainImages/a.jpg", "train"),
    ("testImages/a.jpg", "test"),
    ("valid/images/a.jpg", "val"),
    ("some_folder/a.jpg", None),
])
def test_detect_official_split(folder, expected):
    assert md.detect_official_split(Path(folder)) == expected


@pytest.mark.parametrize("source", sorted(md.SOURCES))
def test_missing_source_folder_prints_clear_message(source, tmp_path, capsys):
    result = md.SOURCES[source](tmp_path / "does_not_exist", tmp_path / "out")
    assert result is None
    assert "Source folder not found" in capsys.readouterr().out


def test_polygon_line_to_box():
    cls, box = md.polygon_line_to_box("7 0.1 0.2 0.3 0.2 0.3 0.6 0.1 0.6")
    assert cls == 7
    assert (box.x, box.y, box.w, box.h) == pytest.approx((0.2, 0.4, 0.2, 0.4))
    assert md.polygon_line_to_box("2 0.5 0.5 0.2 0.2")[1].w == pytest.approx(0.2)  # plain box line
    assert md.polygon_line_to_box("1 0.1 0.2 0.3") is None  # odd number of values


def test_merge_drespnet_maps_rubble_and_people_drops_the_rest(tmp_path, make_image, write_text):
    src, out = tmp_path / "drespnet", tmp_path / "out"
    write_text(src / "data.yaml", "names: ['Rubble', 'Civilians', 'Damaged building']\n")
    make_image(src / "train" / "images" / "frame_0001.jpg")
    write_text(src / "train" / "labels" / "frame_0001.txt",
               "0 0.1 0.1 0.4 0.1 0.4 0.5\n"   # rubble polygon
               "1 0.6 0.6 0.7 0.6 0.7 0.8\n"   # civilian -> person
               "2 0.0 0.0 1.0 0.0 1.0 1.0\n")  # damaged building -> dropped
    stats = md.merge_drespnet(src, out)
    label = only_file(out / "labels", "*/*.txt")
    assert sorted(row[0] for row in read_labels(label)) == [PERSON, md.RUBBLE]
    assert stats.skipped["DRespNeT 'Damaged building' (not mapped)"] == 1


def test_water_boxes_from_mask():
    import numpy as np

    mask = np.zeros((100, 200), np.uint8)
    mask[10:30, 20:60] = 5  # water: kept
    mask[60:90, 120:180] = 3  # flooded road: kept, separate region
    mask[0:50, 150:200] = 8  # pool: not water for us
    mask[95, 5] = 5  # one stray pixel: below the minimum area
    boxes = sorted(md.water_boxes_from_mask(mask), key=lambda b: b.x)
    assert [b.cls for b in boxes] == [md.WATER, md.WATER]
    assert (boxes[0].x, boxes[0].y, boxes[0].w, boxes[0].h) == pytest.approx((0.2, 0.2, 0.2, 0.2))
    assert (boxes[1].x, boxes[1].w) == pytest.approx((0.75, 0.3))


def test_merge_floodnet(tmp_path, make_image):
    src, out = tmp_path / "floodnet", tmp_path / "out"
    mask = Image.new("L", (100, 100), 0)
    mask.paste(5, (0, 0, 50, 50))  # top-left quarter is water
    for split, name, colour in [("train", "7001", (10, 10, 10)), ("test", "7002", (200, 200, 200))]:
        make_image(src / split / f"{split}-org-img" / f"{name}.jpg", 100, 100, colour)  # distinct, so not deduped
        (src / split / f"{split}-label-img").mkdir(parents=True)
        mask.save(src / split / f"{split}-label-img" / f"{name}_lab.png")
    make_image(src / "train" / "train-org-img" / "7003.jpg", 100, 100)  # no mask: skipped

    stats = md.merge_floodnet(src, out)
    assert stats.images["test"] == 1 and sum(stats.images.values()) == 2  # masks not merged as images
    assert stats.skipped["image without label mask"] == 1
    label = only_file(out / "labels" / "test")
    assert [row[0] for row in read_labels(label)] == [md.WATER]
    assert read_labels(label)[0][1:] == pytest.approx((0.25, 0.25, 0.5, 0.5))


def test_guess_video_group():
    assert md.guess_video_group("DJI_0012_frame_0045") == "DJI_0012_frame"
    assert md.guess_video_group("0001") == "0001"  # only a number: its own group


def test_unrecognisable_video_names_fall_back_to_per_image_split():
    """'AoF00001', 'AoF00002', ... all guess to group 'AoF', which would be useless."""
    samples = [md.Sample(Path(f"AoF{i:05d}.jpg"), f"AoF{i:05d}.jpg", [], md.guess_video_group(f"AoF{i:05d}"), None)
               for i in range(200)]
    note = md.assign_splits("x", samples, groups_reliable=False)
    assert "NOT detectable" in note
    assert {s.split for s in samples} == {"train", "val", "test"}


# ---------------------------------------------------------------------------
# VisDrone
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("line, kind, cls", [
    ("10,10,20,10,1,1,0,0", "box", PERSON),  # pedestrian
    ("10,10,20,10,1,2,0,0,", "box", PERSON),  # people, trailing comma
    ("10,10,20,10,1,4,0,0", "skip", None),  # car
    ("10,10,20,10,1,11,0,0", "skip", None),  # others
    ("60,0,20,20,0,0,0,0", "ignore", None),  # ignored region
    ("not,a,line", "skip", None),
])
def test_parse_visdrone_line(line, kind, cls):
    result_kind, payload = md.parse_visdrone_line(line, img_w=100, img_h=50)
    assert result_kind == kind
    if kind == "box":
        assert payload.cls == cls
        assert (payload.x, payload.y, payload.w, payload.h) == pytest.approx((0.2, 0.3, 0.2, 0.2))


def test_merge_visdrone(tmp_path, make_image, write_text):
    src, out = tmp_path / "visdrone", tmp_path / "out"
    name = "0000001_00001_d_0000001"
    make_image(src / "VisDrone2019-DET-val" / "images" / f"{name}.jpg", 100, 50)
    write_text(
        src / "VisDrone2019-DET-val" / "annotations" / f"{name}.txt",
        "10,10,20,10,1,1,0,0\n"  # pedestrian
        "40,10,10,10,1,2,0,0\n"  # people
        "0,30,20,10,1,4,0,0\n"  # car: dropped
        "60,0,20,20,0,0,0,0\n",  # ignored region: painted grey
    )
    stats = md.merge_visdrone(src, out)

    label = only_file(out / "labels" / "val")
    assert label.name == f"visdrone__{name}.txt"
    assert [row[0] for row in read_labels(label)] == [PERSON, PERSON]
    assert stats.boxes[("val", PERSON)] == 2

    # The ignored region (x 60-80, y 0-20) must be grey; the rest stays white.
    with Image.open(only_file(out / "images" / "val")) as img:
        r, g, b = img.convert("RGB").getpixel((70, 10))
        assert abs(r - 114) < 6 and abs(g - 114) < 6 and abs(b - 114) < 6
        assert img.convert("RGB").getpixel((5, 45))[0] > 240


def test_visdrone_sequence_shared_by_train_and_val_moves_to_train(tmp_path, make_image, write_text):
    src, out = tmp_path / "visdrone", tmp_path / "out"
    for split, name, colour in [("train", "0000072_00000_d_0000001", (1, 1, 1)),
                                ("val", "0000072_02834_d_0000003", (2, 2, 2)),
                                ("val", "0000099_00000_d_0000001", (3, 3, 3))]:
        make_image(src / f"VisDrone2019-DET-{split}" / "images" / f"{name}.jpg", 8, 8, colour)
        write_text(src / f"VisDrone2019-DET-{split}" / "annotations" / f"{name}.txt", "1,1,4,4,1,1,0,0\n")
    md.merge_visdrone(src, out)
    split_of = {row["group"]: row["split"] for row in manifest_rows(out, "visdrone")}
    assert split_of == {"0000072": "train", "0000099": "val"}


def test_visdrone_frames_of_one_video_stay_in_one_split(tmp_path, make_image, write_text):
    """With only a train folder, val is carved out, but never splitting a video."""
    src, out = tmp_path / "visdrone", tmp_path / "out"
    for seq in range(40):
        for frame in range(3):
            name = f"{seq:07d}_{frame:05d}_d_0000001"
            make_image(src / "VisDrone2019-DET-train" / "images" / f"{name}.jpg", 8, 8, (seq * 6, frame * 80, 0))
            write_text(src / "VisDrone2019-DET-train" / "annotations" / f"{name}.txt", "1,1,4,4,1,1,0,0\n")
    md.merge_visdrone(src, out)

    splits_per_video = {}
    for row in manifest_rows(out, "visdrone"):
        splits_per_video.setdefault(row["group"], set()).add(row["split"])
    assert len(splits_per_video) == 40
    assert all(len(splits) == 1 for splits in splits_per_video.values())
    assert any("val" in s for s in splits_per_video.values())  # some video went to val


# ---------------------------------------------------------------------------
# SARD
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name, expected", [
    ("Standing", PERSON),
    ("walking", PERSON),
    ("RUNNING", PERSON),
    ("Lying", PERSON),
    ("Sitting", PERSON),
    ("Not Defined", PERSON),
    ("not_defined", PERSON),
    ("Flying", None),
])
def test_map_sard_label(name, expected):
    class_id, reason = md.map_sard_label(name)
    assert class_id == expected
    if expected is None:
        assert reason
    if name == "Flying":
        assert "unrecognised" in reason


ALL_POSTURES = [
    ("Standing", 0, 0, 20, 40),
    ("Walking", 30, 0, 50, 40),
    ("Running", 60, 0, 80, 40),
    ("Lying", 0, 60, 40, 80),
    ("Sitting", 120, 60, 160, 90),
    ("Not Defined", 170, 60, 190, 90),
    ("Flying", 60, 60, 100, 90),  # not a SARD label
]


def test_merge_sard_voc(tmp_path, make_image, write_text):
    src, out = tmp_path / "sard", tmp_path / "out"
    make_image(src / "images" / "clipA_0001.jpg", 200, 100)
    write_text(src / "annotations" / "clipA_0001.xml", voc_xml(200, 100, ALL_POSTURES))
    stats = md.merge_sard(src, out)

    label = only_file(out / "labels", "*/*.txt")
    assert sorted(row[0] for row in read_labels(label)) == [PERSON] * 6
    assert stats.skipped["SARD unrecognised label 'Flying'"] == 1
    # The unrecognised object is painted grey so it doesn't count as background.
    with Image.open(only_file(out / "images", "*/*.jpg")) as img:
        assert abs(img.convert("RGB").getpixel((80, 75))[0] - 114) < 6


def test_merge_sard_yolo_with_classes_txt(tmp_path, make_image, write_text):
    src, out = tmp_path / "sard", tmp_path / "out"
    write_text(src / "classes.txt", "Standing\nWalking\nRunning\nSitting\nLying\nNot Defined\n")
    make_image(src / "images" / "x_0001.jpg", 100, 100)
    write_text(src / "labels" / "x_0001.txt",
               "0 0.5 0.5 0.1 0.1\n4 0.2 0.2 0.1 0.1\n3 0.8 0.8 0.1 0.1\n")
    md.merge_sard(src, out)
    label = only_file(out / "labels", "*/*.txt")
    assert sorted(row[0] for row in read_labels(label)) == [PERSON] * 3


def test_merge_sard_yolo_without_class_names_is_skipped(tmp_path, make_image, write_text):
    """Without class names we can't know what each number means, so don't guess."""
    src, out = tmp_path / "sard", tmp_path / "out"
    make_image(src / "images" / "x_0001.jpg")
    write_text(src / "labels" / "x_0001.txt", "0 0.5 0.5 0.1 0.1\n")
    stats = md.merge_sard(src, out)
    assert sum(stats.images.values()) == 0
    assert any("no classes.txt" in reason for reason in stats.skipped)


# ---------------------------------------------------------------------------
# HERIDAL
# ---------------------------------------------------------------------------
def test_merge_heridal(tmp_path, make_image, write_text):
    src, out = tmp_path / "heridal", tmp_path / "out"
    make_image(src / "trainImages" / "train_1.jpg", 100, 100)
    write_text(src / "trainImages" / "train_1.xml", voc_xml(100, 100, [("human", 10, 10, 20, 20)]))
    make_image(src / "testImages" / "test_1.jpg", 100, 100, (0, 0, 0))
    write_text(src / "testImages" / "test_1.xml",
               voc_xml(100, 100, [("person", 10, 10, 20, 20), ("human", 50, 50, 60, 60)]))
    make_image(src / "patches" / "positive" / "p1.jpg", 81, 81)  # must be ignored
    stats = md.merge_heridal(src, out)

    assert stats.images["test"] == 1  # official test split kept
    assert sum(stats.images.values()) == 2  # patch not included
    for label in all_label_files(out):
        assert all(row[0] == PERSON for row in read_labels(label))
    assert len(read_labels(only_file(out / "labels" / "test"))) == 2


def test_merge_heridal_voc_repack_uses_imagesets_and_skips_macos_junk(tmp_path, make_image, write_text):
    """The 'heridal_keras_retinanet_voc' layout: splits come from ImageSets/Main/*.txt."""
    src, out = tmp_path / "heridal", tmp_path / "out"
    voc = src / "heridal_keras_retinanet_voc"
    for i, (name, split) in enumerate([("train_A_0001", "train"), ("train_A_0002", "val"), ("test_B_0001", "test")]):
        make_image(voc / "JPEGImages" / f"{name}.jpg", 100, 100, (i * 80, 0, 0))
        write_text(voc / "Annotations" / f"{name}.xml", voc_xml(0, 0, [("person", 10, 10, 20, 20)]))
        write_text(voc / "ImageSets" / "Main" / f"{split}.txt", name + "\n")
    make_image(voc / "JPEGImages" / "train_A_9999.jpg", 100, 100)  # in no split list
    # macOS zip junk: '._' metadata files that only look like images.
    write_text(src / "__MACOSX" / "heridal_keras_retinanet_voc" / "JPEGImages" / "._train_A_0001.jpg", "junk")
    write_text(voc / "JPEGImages" / "._test_B_0001.jpg", "junk")

    stats = md.merge_heridal(src, out)  # would crash trying to open the junk files
    assert dict(stats.images) == {"train": 1, "val": 1, "test": 1}
    assert stats.skipped["image not in any ImageSets split list"] == 1
    assert (out / "labels" / "test" / "heridal__test_B_0001.txt").is_file()


def test_merge_heridal_drops_unlabelled_images_and_copies_of_test_images(tmp_path, make_image, write_text):
    src, out = tmp_path / "heridal", tmp_path / "out"
    voc = src / "heridal_keras_retinanet_voc"
    person = [("person", 10, 10, 20, 20)]
    for name, split, colour, objects in [
        ("a", "train", (0, 0, 0), person),
        ("b", "train", (90, 0, 0), person),  # same file as the test image
        ("c", "val", (90, 0, 0), person),  # same file as the test image
        ("d", "test", (90, 0, 0), person),
        ("e", "train", (200, 0, 0), []),  # nobody labelled
    ]:
        make_image(voc / "JPEGImages" / f"{name}.jpg", 100, 100, colour)
        write_text(voc / "Annotations" / f"{name}.xml", voc_xml(100, 100, objects))
        lists = voc / "ImageSets" / "Main" / f"{split}.txt"
        write_text(lists, (lists.read_text() if lists.exists() else "") + name + "\n")

    stats = md.merge_heridal(src, out)
    assert [p.name for p in all_label_files(out)] == ["heridal__d.txt", "heridal__a.txt"]  # test/, train/
    assert stats.skipped["identical image already in test or val"] == 2
    assert stats.skipped["no boxes (may contain unlabelled people)"] == 1


# ---------------------------------------------------------------------------
# D-Fire
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("line, expected", [
    ("0 0.5 0.5 0.2 0.2", SMOKE),
    ("1 0.5 0.5 0.2 0.2", FIRE),
    ("2 0.5 0.5 0.2 0.2", None),  # unknown class
    ("garbage", None),
])
def test_remap_dfire_line(line, expected):
    box, reason = md.remap_dfire_line(line)
    if expected is None:
        assert box is None and reason
    else:
        assert box.cls == expected
        assert (box.x, box.y, box.w, box.h) == pytest.approx((0.5, 0.5, 0.2, 0.2))


def test_merge_dfire_adds_autolabelled_people(tmp_path, make_image, write_text):
    src, out = tmp_path / "raw" / "dfire", tmp_path / "out"
    make_image(src / "train" / "images" / "WEB00001.jpg")
    write_text(src / "train" / "labels" / "WEB00001.txt", "1 0.5 0.5 0.2 0.2\n")  # fire
    write_text(tmp_path / "raw" / "dfire_people" / "WEB00001.txt", "0 0.2 0.5 0.1 0.4\n")
    stats = md.merge_dfire(src, out)
    label = only_file(out / "labels", "*/*.txt")
    assert sorted(row[0] for row in read_labels(label)) == [PERSON, FIRE]
    assert stats.skipped["person box added by autolabel_people.py (machine label)"] == 1


def test_merge_dfire_keeps_negatives_and_reruns_cleanly(tmp_path, make_image, write_text):
    src, out = tmp_path / "dfire", tmp_path / "out"
    make_image(src / "train" / "images" / "AoF00001.jpg")
    write_text(src / "train" / "labels" / "AoF00001.txt", "0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n")
    make_image(src / "test" / "images" / "AoF00002.jpg", colour=(0, 0, 0))
    write_text(src / "test" / "labels" / "AoF00002.txt", "")  # no fire, no smoke
    stats = md.merge_dfire(src, out)

    negative = only_file(out / "labels" / "test")
    assert negative.read_text() == ""  # kept, and still empty
    assert stats.boxes[("test", FIRE)] == 0
    assert sum(stats.boxes[(s, SMOKE)] for s in md.SPLITS) == 1
    assert sum(stats.boxes[(s, FIRE)] for s in md.SPLITS) == 1

    md.merge_dfire(src, out)  # second run must not leave duplicates behind
    assert len(all_label_files(out)) == 2
