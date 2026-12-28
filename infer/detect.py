"""Scene-awareness detector: people + hazard flags, using our fine-tuned weights.

Like baseline.py, but:
  * loads our trained model (default weights/bmett_v1.pt), which knows
    person, fire, smoke, water and rubble (water/rubble have no training data yet)
  * tracks people and labels anyone who stays still as "CHECK FIRST"
  * draws hazards (fire, smoke, water, rubble) in their own colours
  * shows the confidence on EVERY box
  * low-confidence boxes are drawn DASHED and labelled "unknown <class>",
    never hidden, so a responder can still look

This is an attention aid, not triage. No box does not mean "safe".

Example:
    python infer/detect.py data/samples/test.mp4 --show
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# Reuse the baseline's helpers instead of copying them.
from baseline import COLOR_TEXT, SAFETY_BANNER, default_output_path, draw_label, put_text, track_is_stationary

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = REPO_ROOT / "weights" / "bmett_v1.pt"

# BGR colours. People are green/orange like the baseline; hazards get warm/blue tones.
COLOR_PERSON = (0, 200, 0)  # green: person, moving
COLOR_CHECK_FIRST = (0, 165, 255)  # orange: person who has stayed still
COLOR_UNKNOWN = (160, 160, 160)  # grey, dashed: low confidence, any class
HAZARD_COLORS = {
    "fire": (0, 0, 255),  # red
    "smoke": (200, 200, 200),  # light grey (solid, unlike "unknown")
    "water": (255, 120, 0),  # blue
    "rubble": (40, 100, 160),  # brown
}
COLOR_OTHER = (255, 0, 255)  # magenta: a class this script doesn't know


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect people and hazards in a drone video and save an annotated copy.")
    parser.add_argument("video", type=Path, help="Path to the input video")
    parser.add_argument("--output", type=Path, help="Annotated output video (default: <input>_annotated.mp4)")
    parser.add_argument("--model", type=Path, default=DEFAULT_WEIGHTS,
                        help="Fine-tuned weights (default: weights/bmett_v1.pt)")
    parser.add_argument("--conf", type=float, default=0.10,
                        help="Lowest confidence reported at all (default: 0.10)")
    parser.add_argument("--unknown-below", type=float, default=0.40,
                        help="Boxes below this confidence are dashed and labelled 'unknown' (default: 0.40)")
    parser.add_argument("--imgsz", type=int, default=960,
                        help="Model input size (default: 960, what bmett_v1 was trained at)")
    parser.add_argument("--stationary-seconds", type=float, default=5.0,
                        help="How long a person must stay still to be marked CHECK FIRST (default: 5)")
    parser.add_argument("--movement-threshold", type=float, default=12.0,
                        help="Max movement in pixels that still counts as 'still' (default: 12)")
    parser.add_argument("--show", action="store_true", help="Show a live window (press q to stop)")
    args = parser.parse_args()

    if not args.model.is_file():
        parser.error(f"weights not found: {args.model} (train first, or pass --model)")
    if args.stationary_seconds <= 0:
        parser.error("--stationary-seconds must be greater than zero")
    if args.movement_threshold < 0:
        parser.error("--movement-threshold cannot be negative")
    if not 0 <= args.conf <= args.unknown_below <= 1:
        parser.error("need 0 <= --conf <= --unknown-below <= 1")
    if args.imgsz < 32 or args.imgsz % 32 != 0:
        parser.error("--imgsz must be a multiple of 32 (e.g. 640, 960, 1280)")
    return args


def box_style(class_name: str, confidence: float, unknown_below: float, still: bool):
    """Decide how one box looks. Returns (label, colour, dashed).

    Kept separate from drawing so it can be tested without a video.
    """
    if confidence < unknown_below:
        return f"unknown {class_name} {confidence:.2f}", COLOR_UNKNOWN, True
    if class_name == "person":
        if still:
            return f"CHECK FIRST person {confidence:.2f}", COLOR_CHECK_FIRST, False
        return f"person {confidence:.2f}", COLOR_PERSON, False
    return f"{class_name} {confidence:.2f}", HAZARD_COLORS.get(class_name, COLOR_OTHER), False


def draw_dashed_rectangle(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int, color, dash: int = 8) -> None:
    """OpenCV has no dashed rectangle, so draw each side as short line segments."""
    for (ax, ay), (bx, by) in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        length = max(abs(bx - ax), abs(by - ay))
        for start in range(0, length, dash * 2):
            end = min(start + dash, length)
            p = (ax + (bx - ax) * start // max(length, 1), ay + (by - ay) * start // max(length, 1))
            q = (ax + (bx - ax) * end // max(length, 1), ay + (by - ay) * end // max(length, 1))
            cv2.line(frame, p, q, color, 2)


def main() -> None:
    args = parse_args()

    video_path = args.video.expanduser()
    if not video_path.is_file():
        raise SystemExit(f"Input video does not exist: {video_path}")
    output_path = (args.output or default_output_path(video_path)).expanduser()
    if output_path.resolve() == video_path.resolve():
        raise SystemExit("Output video must not overwrite the input video.")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise SystemExit(f"Could not open input video: {video_path}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0

    model = YOLO(str(args.model))
    names = model.names  # {0: 'person', 1: 'fire', ...} read from the weights, not hard-coded

    writer = None
    track_history: dict[int, deque] = {}  # person track ID -> recent (time, x, y) centres
    last_seen: dict[int, float] = {}
    frame_number = 0
    counts: dict[str, int] = {}
    start_time = time.perf_counter()

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            height, width = frame.shape[:2]
            if writer is None:
                writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
                if not writer.isOpened():
                    raise SystemExit(f"Could not create output video: {output_path}")

            timestamp = frame_number / fps
            # Track every class; only people use the IDs (for the stationary timer).
            result = model.track(frame, persist=True, conf=args.conf, imgsz=args.imgsz,
                                 tracker="bytetrack.yaml", verbose=False)[0]
            boxes = result.boxes
            coords = boxes.xyxy.cpu().numpy() if boxes is not None else []
            confs = boxes.conf.cpu().numpy() if boxes is not None else []
            classes = boxes.cls.int().cpu().numpy() if boxes is not None else []
            ids = boxes.id.int().cpu().numpy() if boxes is not None and boxes.id is not None else None

            counts = {"person": 0, "check first": 0, "hazard": 0, "unknown": 0}
            for i, (x1, y1, x2, y2) in enumerate(coords.astype(int) if len(coords) else []):
                class_name = names.get(int(classes[i]), str(classes[i]))
                confidence = float(confs[i])
                still = False

                # Stationary check only for confident, tracked people.
                if class_name == "person" and confidence >= args.unknown_below and ids is not None:
                    track_id = int(ids[i])
                    points = track_history.setdefault(track_id, deque())
                    points.append((timestamp, (x1 + x2) / 2, (y1 + y2) / 2))
                    last_seen[track_id] = timestamp
                    still = track_is_stationary(points, timestamp, args.stationary_seconds, args.movement_threshold)

                label, color, dashed = box_style(class_name, confidence, args.unknown_below, still)
                if dashed:
                    counts["unknown"] += 1
                    draw_dashed_rectangle(frame, x1, y1, x2, y2, color)
                else:
                    if class_name == "person":
                        counts["check first" if still else "person"] += 1
                    else:
                        counts["hazard"] += 1
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if still else 2)
                draw_label(frame, label, x1, y1, color)

            # Forget people not seen for a while (keeps short misses from resetting the timer).
            for track_id in [t for t, s in last_seen.items() if timestamp - s > max(args.stationary_seconds * 2, 10)]:
                last_seen.pop(track_id, None)
                track_history.pop(track_id, None)

            people = counts["person"] + counts["check first"]
            put_text(frame, f"People: {people}  Check first: {counts['check first']}  "
                               f"Hazards: {counts['hazard']}  Unknown: {counts['unknown']}",
                     (16, 32), 0.8, COLOR_TEXT)
            put_text(frame, SAFETY_BANNER, (16, height - 16), 0.6, COLOR_TEXT)

            writer.write(frame)
            frame_number += 1
            if args.show:
                cv2.imshow("BMETT-Drone detector", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    if frame_number == 0:
        raise SystemExit(f"No video frames could be read from: {video_path}")
    elapsed = time.perf_counter() - start_time
    print(f"Annotated video saved to: {output_path} ({frame_number} frames, {frame_number / elapsed:.1f} frames/s)")
    print(f"Last frame: {counts}")


if __name__ == "__main__":
    main()
