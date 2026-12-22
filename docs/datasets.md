# Datasets

This page lists every dataset the project draws on: where it comes from, how to
download it **by hand**, where to put it, and whether its licence is confirmed.
No script in this repo downloads data. Only the merged labels, manifests and
`data.yaml` under `data/merged/` are committed; raw data and images are git-ignored.

> **Licences:** every licence below is marked **check before use** unless a
> team member has read the dataset's own licence file and written the result
> here. Mirrors (Roboflow, Hugging Face, Kaggle) often list a different licence
> from the original. The original publisher's terms are the ones that count.

## Summary

| Folder (`data/raw/…`) | Dataset | Gives us | Converter | Licence status |
|---|---|---|---|---|
| `visdrone/` | VisDrone2019-DET | person | ✅ `merge_visdrone` | Check before use (likely non-commercial) |
| `sard/` | SARD (not obtained: needs an IEEE DataPort subscription) | person | ✅ `merge_sard` | Check before use |
| `heridal/` | HERIDAL | person | ✅ `merge_heridal` | Check before use |
| `dfire/` | D-Fire | fire, smoke | ✅ `merge_dfire` | Check before use (reported CC0) |
| `drespnet/` | DRespNeT | rubble | ⛔ TODO stub | Check before use (authors ask to be contacted) |
| `floodnet/` | FloodNet (Supervised v1.0) | water | ⛔ TODO stub | Check before use (reported CDLA-Permissive) |
| (none) | AIDER | — | **Not used** | Non-commercial licence, so excluded from this project |

When the folders are in place, run:

```powershell
python scripts/merge_datasets.py      # builds data/merged/
python scripts/check_dataset.py --preview 20 --find-duplicates
```

Then open `runs/label_preview/` and check by eye that the boxes sit on the
right things.

---

## VisDrone2019-DET

- **Source:** https://github.com/VisDrone/VisDrone-Dataset (Task 1: object
  detection in images).
- **Download by hand:** on the GitHub page, use the links for
  **trainset**, **valset** and **testset-dev** of *Task 1*. The test-challenge
  set has no labels, so it is no use here. You get three zip files, about 2 GB
  in total.
- **Put it here:** unzip all three into `data/raw/visdrone/`:

  ```
  data/raw/visdrone/
    VisDrone2019-DET-train/   images/*.jpg   annotations/*.txt
    VisDrone2019-DET-val/     images/*.jpg   annotations/*.txt
    VisDrone2019-DET-test-dev/images/*.jpg   annotations/*.txt
  ```

- **Label mapping:** `pedestrian` (1) and `people` (2) → person. Everything else (vehicles, bicycles, "others") is dropped.
  - VisDrone's `people` means any pose other than standing or walking. Most of
    those boxes are riders on scooters and motorbikes, so they must not be used
    as "lying person" labels.
  - **Ignored regions** (category 0) are crowds nobody labelled. The script
    paints them grey so the model isn't taught that those people are
    background (`--no-mask` turns this off).
- **Splits:** official train / val / test-dev are kept. File names start with
  the video sequence number (`0000072_…`), so if val ever has to be carved
  from train, whole videos move together.
  - ⚠️ 24 video sequences appear in both the official train and val splits, so
    val scores are somewhat inflated. `check_dataset.py` reports these. The
    test split isn't affected.
- **Licence:** **check before use.** The Hugging Face mirror's dataset card
  describes CC BY-NC-SA 3.0 (non-commercial) in its text but lists
  `cc-by-sa-3.0` in its metadata. Read the official repo's terms.

## SARD (Search and Rescue Image Dataset for Person Detection)

- **Source:** IEEE DataPort,
  https://ieee-dataport.org/documents/search-and-rescue-image-dataset-person-detection-sard
  (DOI 10.21227/ahxm-k331). By S. Sambolek and M. Ivašić-Kos. 1,981 frames
  taken from drone videos of actors in poses including injured and exhausted.
- **Download by hand:** sign in to IEEE DataPort with your own (free) account
  in a browser and download the dataset files. You need **the original
  release**: it has the posture classes (Standing, Walking, Running, Sitting,
  Lying, Not Defined). The Roboflow "SARD_YOLO" copy merges all of these into
  one "person" class, so it could never support a "lying person" class later.
- **Put it here:** unzip into `data/raw/sard/`. The script searches every
  folder level, so the exact layout doesn't matter much. Both of these work:

  ```
  data/raw/sard/                         data/raw/sard/
    images/*.jpg                           *.jpg
    annotations/*.xml   (LabelImg VOC)     *.xml   (same folder)
  ```

  If your copy has YOLO `.txt` labels instead, keep the `classes.txt` (or a
  `data.yaml`) that lists the class names. Without it the script can't tell
  which number means "Lying", so it skips those images and tells you so.
- **Label mapping:** every posture → person. A box with an unrecognised label is
  painted grey rather than left in as background.
- **Splits:** SARD has no official split. The frames come from videos, so the
  script guesses the video from the file name by dropping the trailing frame
  number (e.g. `clip3_frame_0045` → `clip3_frame`). **If the file names don't
  say which video a frame came from, the guess is useless. The script then
  splits per image and prints "source video NOT detectable", which means near
  identical frames can land in both train and test and inflate the scores.**
  Check that line in the output after merging. If it appears, look at the file
  names and teach `merge_sard` the real naming pattern.
- **Licence:** **check before use.** The IEEE DataPort page doesn't show a
  licence. Look at the terms shown when you download, and cite the dataset.

## HERIDAL

- **Source:** University of Split (FESB), project IPSAR. The commonly cited
  page is http://ipsar.fesb.unist.hr/HERIDAL%20database.html. **This link is
  not verified (we couldn't confirm it's still online).** If it's down, the
  paper "Rethinking Drone-Based Search and Rescue with Aerial Person Detection"
  (arXiv 2111.09406) and its repos point to copies.
- **Download by hand:** download the full-size images with their XML
  annotations. You don't need the "patches" (81×81 crops). The script skips
  any folder whose name contains "patch".
- **⚠️ Known problem with one copy:** a 2026 paper reports that the Zenodo
  repackaging (record 5662351) differs from the published split. In that copy,
  **66 of its 103 test images are byte-identical to training images.** If you
  use that copy, run `check_dataset.py --find-duplicates`. It lists every
  identical image found in two splits. The merge script already handles this: it
  keeps the test copy and drops the train/val ones (65 in the team's copy).
- **Put it here:** either of these two layouts works.

  ```
  Original release:                    VOC repack (what the team has):
  data/raw/heridal/                    data/raw/heridal/
    trainImages/*.jpg + *.xml            heridal_keras_retinanet_voc/
    testImages/*.jpg  + *.xml              JPEGImages/*.jpg
                                           Annotations/*.xml
                                           ImageSets/Main/{train,val,test}.txt
  ```

  The extra `heridal_keras_retinanet_voc/` folder level is fine, because the
  script searches every level. A `__MACOSX/` folder from a Mac-made zip is
  ignored, and so are `._*` files.
- **Label mapping:** every object → person. HERIDAL doesn't record posture.
- **Images with no boxes are left out** (561 in the team's copy, all train/val):
  some visibly contain people, which would teach the model to ignore them.
- **Splits:** for the original release, the official train/test are kept and
  val is carved from train. For the VOC repack, the `ImageSets/Main` lists
  decide train/val/test, and images in no list are skipped. In the team's copy
  that's 37 images, none of which has an XML file. These are separate still
  photos, not video, so each image is its own group.
- **Licence:** **check before use.** A Roboflow copy is listed as CC BY 4.0,
  but that is a converted copy, not the original release.

## D-Fire

- **Source:** https://github.com/gaiasd/DFireDataset. About 21,500 images
  with fire and/or smoke, or neither.
- **Download by hand:** follow the download link in the repo's README. It is
  already in YOLO format.
- **Put it here:**

  ```
  data/raw/dfire/
    train/images/*.jpg   train/labels/*.txt
    test/images/*.jpg    test/labels/*.txt
  ```

- **Label mapping:** D-Fire `0` (smoke) → 2 smoke; `1` (fire) → 1 fire.
  **Check this against the D-Fire README.** If the previews show "fire" on
  smoke, swap `DFIRE_CLASS_MAP` in `scripts/merge_datasets.py`. Images with
  empty label files have no fire or smoke. They are kept as negatives, which
  helps cut false alarms.
- **Splits:** official train/test are kept and val is carved from train **per
  image**. File names (e.g. `AoF06723`) don't identify the source video, so
  frames from the same video may end up in both train and val. We don't know
  whether D-Fire's own train/test split is video-disjoint.
- **People in these images are not labelled.** In a random sample of 243 train
  images, a stock YOLOv8n found a confident person in 5% (the real share is
  higher). It slightly teaches the model to ignore people near fire or smoke.
- **Note:** these are mostly ground-level and web photos, not drone footage.
  Expect a domain gap.
- **Licence:** **check before use.** Secondary sources report CC0 (a Gitee
  mirror and an arXiv paper). Read the LICENSE in the official repo.

## DRespNeT (TODO stub: rubble)

- **Source:** "DRespNeT: A UAV Dataset and YOLOv8-DRN Model for Aerial
  Instance Segmentation of Building Access Points for Post-Earthquake
  Search-and-Rescue Missions", arXiv 2508.16016. The data is on figshare
  (https://figshare.com/s/66d3116a0de5b7d827fb, a YOLOv8 instance
  segmentation export). Drone footage after the 2023 Türkiye–Syria earthquake,
  with 28 classes including rubble, debris levels, damaged buildings and
  civilians.
- **Put it here:** `data/raw/drespnet/`. Unzip the export as is. The stub
  only checks the folder exists for now.
- **What the converter still needs** (see the TODO in `merge_drespnet`): turn
  polygons into boxes, and decide **as a team** which of its classes count as
  "rubble".
- **Licence:** **check before use.** The figshare record asks users who want
  to use or cite the data to contact the authors. One third-party project
  lists it as MIT, but that isn't the original statement. Don't train on it
  until the authors have replied.

## FloodNet Supervised v1.0 (TODO stub: water)

- **Source:** https://github.com/BinaLab/FloodNet-Supervised_v1.0 (post-flood
  drone images after Hurricane Harvey).
- **Download by hand:** use the Dropbox link in the repo README.
- **Put it here:** `data/raw/floodnet/`, unzipped as is.
- **What the converter still needs** (see the TODO in `merge_floodnet`):
  FloodNet uses **segmentation masks**, not boxes. Water is mask class 5.
  Flooded roads (3) and flooded buildings (1) are separate classes. Each
  connected water region has to become a box. Boxes fit large water bodies
  poorly, so a segmentation model may suit water better later.
- **Licence:** **check before use.** Reported as Community Data License
  Agreement (permissive), but we haven't read it ourselves.

## AIDER: not used

AIDER (aerial disaster scene classification) is released for **non-commercial
use** only, so it is excluded from this project. It also has image-level
labels only, with no boxes, so it would not fit this pipeline anyway.

---

## How the merged dataset is built

- Output goes to `data/merged/images/{train,val,test}/` and
  `data/merged/labels/{train,val,test}/`. Every file is named
  `<source>__<original name>`, so you can always tell where it came from.
- `data/merged/manifests/<source>.csv` records, for every output image, its
  original path, its split and its source-video group.
  `check_dataset.py` uses this to confirm no video spans two splits.
- **Splits are deterministic.** They are chosen from a hash of the video
  group name, so re-running gives the same split, and adding a new dataset
  doesn't reshuffle the old ones.
- Re-running a source first deletes that source's old output files. Other
  sources are left alone.
- `data/merged/data.yaml` lets you zip `data/merged/` and train elsewhere
  (e.g. Colab). The repo-root `data.yaml` points at the same folders.
