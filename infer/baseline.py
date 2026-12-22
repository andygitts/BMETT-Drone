"""Person-only YOLO tracking baseline for incident-scene videos.

What this script does, frame by frame:
  1. Reads a frame from the input video (e.g. footage from the DJI Mini 2 SE).
  2. Runs a pretrained YOLO model, keeping only the COCO "person" class.
  3. Uses Ultralytics' built-in ByteTrack tracker so each person keeps the same
     ID number from one frame to the next.
  4. Splits detections into "person" (confidence at or above --unknown-below)
     and "unknown" (lower confidence). Unknown boxes are drawn in grey and are
     NOT added to the head count, but they are shown so responders can look.
  5. Marks a tracked person as "stationary" if their box centre has stayed
     within --movement-threshold pixels for --stationary-seconds.
  6. Draws boxes, labels, and counters, then writes the frame to the output.

Important: this is an attention aid, not a triage tool. A frame with no boxes
does NOT mean nobody is there; the banner at the bottom says so on every frame.

Example:
    python infer/baseline.py path/to/video.mp4 --show
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# In the COCO dataset (which the pretrained YOLO models were trained on),
# class 0 is "person". We ignore every other class in this baseline.
COCO_PERSON_CLASS = 0

# Box colours. OpenCV uses BGR order (blue, green, red), not RGB.
COLOR_PERSON = (0, 200, 0)  # green: confident detection, moving
COLOR_STATIONARY = (0, 165, 255)  # orange: confident detection, not moving
COLOR_UNKNOWN = (160, 160, 160)  # grey: low confidence, shown as "unknown"
COLOR_TEXT = (255, 255, 255)  # white: counters and banner

# Shown on every output frame so nobody reads an empty area as "safe".
SAFETY_BANNER = "No box does not mean no person. Aid only - not triage."


def parse_args() -> argparse.Namespace:
    """Read command-line options. Nothing is hard-coded; every path is an argument."""
    parser = argparse.ArgumentParser(
        description=(
            "Track people in a video, draw confidence-labelled boxes, and "
            "save an annotated copy."
        )
    )
    parser.add_argument("video", type=Path, help="Path to the input video")
    parser.add_argument(
        "--output",
        type=Path,
        help="Annotated output video (default: <input>_annotated.mp4)",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="Ultralytics model or weights path (default: yolov8n.pt, downloaded on first use)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.10,
        help=(
            "Lowest confidence the detector reports at all (default: 0.10). "
            "Anything below this is not drawn."
        ),
    )
    parser.add_argument(
        "--unknown-below",
        type=float,
        default=0.40,
        help=(
            "Detections with confidence below this are drawn grey as 'unknown' "
            "and left out of the head count (default: 0.40)"
        ),
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help=(
            "Image size the model sees (default: 640). Try 1280 for high-altitude "
            "footage where people are only a few pixels tall; it is slower."
        ),
    )
    parser.add_argument(
        "--stationary-seconds",
        type=float,
        default=5.0,
        help="Time a track must remain within the movement threshold (default: 5)",
    )
    parser.add_argument(
        "--movement-threshold",
        type=float,
        default=12.0,
        help=(
            "Maximum movement in pixels to count a track as stationary (default: 12). "
            "Measured in the image, so it depends on altitude and camera motion."
        ),
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show the annotated video in a live OpenCV window (press q to stop)",
    )
    args = parser.parse_args()

    # Catch impossible settings early with a clear message.
    if args.stationary_seconds <= 0:
        parser.error("--stationary-seconds must be greater than zero")
    if args.movement_threshold < 0:
        parser.error("--movement-threshold cannot be negative")
    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1")
    if not 0 <= args.unknown_below <= 1:
        parser.error("--unknown-below must be between 0 and 1")
    if args.unknown_below < args.conf:
        parser.error("--unknown-below must be at least --conf")
    if args.imgsz < 32 or args.imgsz % 32 != 0:
        parser.error("--imgsz must be a multiple of 32 (e.g. 640, 960, 1280)")
    return args


def default_output_path(video_path: Path) -> Path:
    """Put the output next to the input: clip.mp4 -> clip_annotated.mp4."""
    return video_path.with_name(f"{video_path.stem}_annotated.mp4")


def track_is_stationary(
    points: deque[tuple[float, float, float]],
    now: float,
    duration: float,
    movement_threshold: float,
) -> bool:
    """Return True if a track has stayed inside a small area for `duration` seconds.

    `points` holds (timestamp, centre_x, centre_y) for one track, oldest first.
    This function also trims old points so the deque doesn't grow forever.
    """
    cutoff = now - duration

    # Drop points older than the window, but keep the newest point that is
    # still at or before the cutoff, so the window always covers the full duration.
    while len(points) > 1 and points[1][0] <= cutoff:
        points.popleft()

    # Not enough history yet: we can't say the person has been still for N seconds.
    if len(points) < 2 or now - points[0][0] < duration:
        return False

    # Size of the box that contains every centre point in the window.
    # If its diagonal is small, the person has barely moved.
    xs = [point[1] for point in points]
    ys = [point[2] for point in points]
    movement = float(np.hypot(max(xs) - min(xs), max(ys) - min(ys)))
    return movement <= movement_threshold


def draw_label(frame: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    """Draw a small label just above a box (kept on-screen near the top edge)."""
    cv2.putText(
        frame,
        text,
        (x, max(y - 8, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA,
    )


def main() -> None:
    args = parse_args()

    # --- Check the input and output paths before doing any heavy work. ---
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

    # Frames per second turns frame numbers into seconds for the stationary timer.
    # Some files report 0 or NaN; fall back to 30 fps in that case.
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0

    writer: cv2.VideoWriter | None = None  # created once we know the frame size
    track_history: dict[int, deque[tuple[float, float, float]]] = {}  # ID -> recent centres
    last_seen: dict[int, float] = {}  # ID -> last time (s) the track was detected
    frame_number = 0

    # Numbers for the summary printed at the end.
    person_count = unknown_count = 0  # counts on the most recent frame
    stationary_ids: set[int] = set()
    peak_people = 0  # most confident people seen in any single frame
    seen_track_ids: set[int] = set()  # every confident track ID that appeared
    start_time = None

    try:
        # Loads the weights. "yolov8n.pt" is downloaded automatically the first time.
        model = YOLO(args.model)
        # Start the clock after loading, so the frame rate measures processing only.
        start_time = time.perf_counter()

        while True:
            success, frame = capture.read()
            if not success:
                break  # end of video (or an unreadable frame)

            height, width = frame.shape[:2]
            if writer is None:
                # "mp4v" works everywhere OpenCV does; some browsers won't play it
                # (VLC will). See the README if you need a different codec.
                writer = cv2.VideoWriter(
                    str(output_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (width, height),
                )
                if not writer.isOpened():
                    raise SystemExit(f"Could not create output video: {output_path}")

            # Time in the video, in seconds (not wall-clock time).
            timestamp = frame_number / fps

            # Detect + track in one call. persist=True tells the tracker this frame
            # follows the previous one, so IDs carry over between frames.
            result = model.track(
                frame,
                persist=True,
                classes=[COCO_PERSON_CLASS],
                conf=args.conf,
                imgsz=args.imgsz,
                tracker="bytetrack.yaml",
                verbose=False,
            )[0]

            # Pull the results out of the GPU (if used) into plain numpy arrays.
            boxes = result.boxes
            coordinates = boxes.xyxy.cpu().numpy() if boxes is not None else []
            confidences = boxes.conf.cpu().numpy() if boxes is not None else []
            # The tracker may not assign IDs on the first frames, so ids can be None.
            identifiers = (
                boxes.id.int().cpu().numpy()
                if boxes is not None and boxes.id is not None
                else None
            )

            person_count = 0  # confident detections only
            unknown_count = 0  # low-confidence detections
            stationary_ids: set[int] = set()

            for index, coordinates_for_box in enumerate(coordinates):
                x1, y1, x2, y2 = map(int, coordinates_for_box)
                confidence = float(confidences[index])
                track_id = int(identifiers[index]) if identifiers is not None else None

                # Low-confidence detections: show them as "unknown" so a responder
                # can check, but don't count them as people.
                if confidence < args.unknown_below:
                    unknown_count += 1
                    cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_UNKNOWN, 1)
                    draw_label(frame, f"unknown {confidence:.2f}", x1, y1, COLOR_UNKNOWN)
                    continue

                person_count += 1
                label = f"Person {confidence:.2f}"
                color = COLOR_PERSON

                if track_id is not None:
                    seen_track_ids.add(track_id)
                    # Record this track's box centre so we can tell if it is moving.
                    center_x = (x1 + x2) / 2
                    center_y = (y1 + y2) / 2
                    points = track_history.setdefault(track_id, deque())
                    points.append((timestamp, center_x, center_y))
                    last_seen[track_id] = timestamp

                    if track_is_stationary(
                        points,
                        timestamp,
                        args.stationary_seconds,
                        args.movement_threshold,
                    ):
                        stationary_ids.add(track_id)
                        label += f" ID {track_id} stationary"
                        color = COLOR_STATIONARY
                    else:
                        label += f" ID {track_id}"

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                draw_label(frame, label, x1, y1, color)

            # Forget tracks that haven't been seen for a while. We keep them for a
            # short time so a brief miss (e.g. someone passing under a tree)
            # doesn't reset their stationary timer.
            stale_ids = [
                track_id
                for track_id, seen_at in last_seen.items()
                if timestamp - seen_at > max(args.stationary_seconds * 2, 10)
            ]
            for track_id in stale_ids:
                last_seen.pop(track_id, None)
                track_history.pop(track_id, None)

            # Counters in the top-left corner.
            cv2.putText(
                frame,
                f"People: {person_count}  Stationary: {len(stationary_ids)}  Unknown: {unknown_count}",
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                COLOR_TEXT,
                2,
                cv2.LINE_AA,
            )
            # Safety reminder along the bottom of every frame.
            cv2.putText(
                frame,
                SAFETY_BANNER,
                (16, height - 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                COLOR_TEXT,
                2,
                cv2.LINE_AA,
            )

            writer.write(frame)
            frame_number += 1
            peak_people = max(peak_people, person_count)

            if args.show:
                cv2.imshow("BMETT-Drone person baseline", frame)
                # waitKey(1) lets the window refresh; pressing "q" stops early.
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        # Always release files and windows, even if something above failed.
        capture.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    if frame_number == 0:
        raise SystemExit(f"No video frames could be read from: {video_path}")

    elapsed = time.perf_counter() - start_time
    print(f"Annotated video saved to: {output_path} ({frame_number} frames)")
    print(f"Processing speed: {frame_number / elapsed:.1f} frames/s "
          f"({elapsed:.1f} s; the video itself is {fps:.1f} fps)")
    print(f"Last frame: People {person_count}, Stationary {len(stationary_ids)}, Unknown {unknown_count}")
    print(f"Most people in one frame: {peak_people}")
    # Track IDs over-count people: an ID can change after someone is hidden for a moment.
    print(f"Distinct track IDs seen: {len(seen_track_ids)} (upper bound on distinct people)")


if __name__ == "__main__":
    main()
