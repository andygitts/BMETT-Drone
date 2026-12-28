"""Tests for how infer/detect.py styles each box (no video or model needed)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "infer"))
import detect  # noqa: E402


def test_low_confidence_is_dashed_unknown_not_hidden():
    for name in ("person", "fire", "rubble"):
        label, color, dashed = detect.box_style(name, 0.2, unknown_below=0.4, still=True)
        assert dashed and color == detect.COLOR_UNKNOWN
        assert label == f"unknown {name} 0.20"


def test_still_person_is_check_first_moving_person_is_not():
    assert detect.box_style("person", 0.9, 0.4, still=True)[0] == "CHECK FIRST person 0.90"
    label, color, dashed = detect.box_style("person", 0.9, 0.4, still=False)
    assert label == "person 0.90" and color == detect.COLOR_PERSON and not dashed


def test_hazards_get_their_own_colour_and_confidence():
    label, color, dashed = detect.box_style("fire", 0.75, 0.4, still=False)
    assert label == "fire 0.75" and color == detect.HAZARD_COLORS["fire"] and not dashed
    assert detect.box_style("smoke", 0.5, 0.4, False)[1] != detect.COLOR_UNKNOWN


def test_dashed_rectangle_leaves_gaps():
    frame = np.zeros((50, 100, 3), np.uint8)
    detect.draw_dashed_rectangle(frame, 10, 10, 90, 40, (255, 255, 255), dash=8)
    top_edge = frame[10, 10:90, 0] > 0
    assert top_edge.any() and not top_edge.all()  # some drawn, some gaps
