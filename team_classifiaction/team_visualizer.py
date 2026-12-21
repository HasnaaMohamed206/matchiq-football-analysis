import csv
import re
import cv2

from pathlib import Path
from collections import defaultdict


# =====================================
# Paths and Settings
# =====================================

FRAMES_ROOT = Path("outputs/frames")
TRACKING_ROOT = Path("outputs/tracking")

ASSIGNMENTS_ROOT = Path(
    "outputs/team_classification/final"
)

OUTPUT_ROOT = Path(
    "outputs/team_classification/visualization"
)

VIDEO_FPS = 5

# OpenCV uses BGR format
TEAM_COLORS = {
    0: (0, 0, 255),       # Red
    1: (255, 0, 0),       # Blue
}

UNKNOWN_COLOR = (128, 128, 128)

# =====================================
# Natural Sorting
# =====================================

def natural_key(name):

    name = str(name)

    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", name)
    ]


# =====================================
# Load Player Team Assignments
# =====================================

def load_team_assignments(csv_path):

    assignments = {}

    with open(csv_path, "r", encoding="utf-8-sig") as file:

        reader = csv.DictReader(file)

        for row in reader:

            track_id = row["track_id"]
            team_id = int(row["team_cluster"])

            assignments[track_id] = team_id

    return assignments


# =====================================
# Load Tracking Detections
# =====================================

def load_tracking_data(csv_path):

    detections_by_frame = defaultdict(list)

    with open(csv_path, "r", encoding="utf-8-sig") as file:

        reader = csv.DictReader(file)

        required_columns = {
            "image", "track_id", "class",
            "x1", "y1", "x2", "y2"
        }

        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError(
                "Tracking CSV is missing bounding box columns. "
                "Please regenerate it using the updated tracking.py."
            )

        for row in reader:

            # We only classify players, not the ball
            if row["class"] != "person":
                continue

            detections_by_frame[row["image"]].append(row)

    return detections_by_frame


# =====================================
# Draw Player Information
# =====================================

def draw_player(frame, detection, assignments):

    track_id = detection["track_id"]

    team_id = assignments.get(track_id)

    if team_id is None:
        color = UNKNOWN_COLOR
        team_label = "Unknown"

    else:
        color = TEAM_COLORS.get(team_id, UNKNOWN_COLOR)
        team_label = f"Team {team_id}"

    x1 = int(float(detection["x1"]))
    y1 = int(float(detection["y1"]))
    x2 = int(float(detection["x2"]))
    y2 = int(float(detection["y2"]))

    height, width = frame.shape[:2]

    # Keep coordinates inside the frame
    x1 = max(0, min(x1, width - 1))
    x2 = max(0, min(x2, width - 1))
    y1 = max(0, min(y1, height - 1))
    y2 = max(0, min(y2, height - 1))

    if x2 <= x1 or y2 <= y1:
        return

    # Draw bounding box
    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        color,
        2
    )

    # Player label
    label = f"ID: {track_id} | {team_label}"

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 2

    (text_width, text_height), baseline = cv2.getTextSize(
        label,
        font,
        font_scale,
        thickness
    )

    # Background for text
    label_y = max(y1, text_height + 10)

    cv2.rectangle(
        frame,
        (x1, label_y - text_height - 8),
        (x1 + text_width + 8, label_y + baseline),
        color,
        -1
    )

    cv2.putText(
        frame,
        label,
        (x1 + 4, label_y - 4),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA
    )


# =====================================
# Draw Team Legend
# =====================================

def draw_legend(frame):

    font = cv2.FONT_HERSHEY_SIMPLEX

    cv2.putText(
        frame,
        "TEAM 0",
        (25, 35),
        font,
        0.8,
        TEAM_COLORS[0],
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        frame,
        "TEAM 1",
        (25, 70),
        font,
        0.8,
        TEAM_COLORS[1],
        2,
        cv2.LINE_AA
    )


# =====================================
# Process One Match
# =====================================

def process_match(match_name):

    print(f"\n[INFO] Processing match: {match_name}")

    frames_dir = FRAMES_ROOT / match_name

    tracking_csv = (
        TRACKING_ROOT
        / match_name
        / "tracking_detections.csv"
    )

    assignments_csv = (
        ASSIGNMENTS_ROOT
        / match_name
        / "player_team_assignments.csv"
    )

    output_dir = OUTPUT_ROOT / match_name

    annotated_dir = output_dir / "annotated_frames"

    annotated_dir.mkdir(parents=True, exist_ok=True)

    output_video = output_dir / "team_classified.mp4"

    # Check input files
    if not frames_dir.exists():
        print(f"[ERROR] Frames directory not found: {frames_dir}")
        return

    if not tracking_csv.exists():
        print(f"[ERROR] Tracking CSV not found: {tracking_csv}")
        return

    if not assignments_csv.exists():
        print(f"[ERROR] Assignments CSV not found: {assignments_csv}")
        return

    # Load data
    assignments = load_team_assignments(assignments_csv)

    detections_by_frame = load_tracking_data(tracking_csv)

    image_paths = sorted(
        frames_dir.glob("*.jpg"),
        key=natural_key
    )

    if not image_paths:
        print("[ERROR] No frames found.")
        return

    print(f"[INFO] Frames: {len(image_paths)}")
    print(f"[INFO] Assigned players: {len(assignments)}")

    video_writer = None

    try:

        for index, image_path in enumerate(image_paths):

            frame = cv2.imread(str(image_path))

            if frame is None:
                print(f"[WARNING] Could not read: {image_path}")
                continue

            # Get detections for current frame
            detections = detections_by_frame.get(
                image_path.name,
                []
            )

            # Draw players
            for detection in detections:

                draw_player(
                    frame,
                    detection,
                    assignments
                )

            # Draw legend
            draw_legend(frame)

            # Initialize video writer
            if video_writer is None:

                height, width = frame.shape[:2]

                fourcc = cv2.VideoWriter_fourcc(
                    *"mp4v"
                )

                video_writer = cv2.VideoWriter(
                    str(output_video),
                    fourcc,
                    VIDEO_FPS,
                    (width, height)
                )

                if not video_writer.isOpened():
                    print("[ERROR] Could not create output video.")
                    return

            # Save annotated frame
            cv2.imwrite(
                str(annotated_dir / image_path.name),
                frame
            )

            # Add frame to video
            video_writer.write(frame)

            if (index + 1) % 100 == 0:
                print(
                    f"[INFO] Processed "
                    f"{index + 1}/{len(image_paths)} frames"
                )

    finally:

        if video_writer is not None:
            video_writer.release()

    print("\n[DONE] Visualization completed.")

    print(f"[VIDEO] {output_video}")
    print(f"[FRAMES] {annotated_dir}")


# =====================================
# Main
# =====================================

if __name__ == "__main__":

    if not FRAMES_ROOT.exists():
        print("[ERROR] Frames directory not found.")
        raise SystemExit(1)

    matches = sorted(
        [path.name
        for path in FRAMES_ROOT.iterdir()
        if path.is_dir()] , key=lambda name: natural_key(name)
    )

    if not matches:
        print("[ERROR] No match folders found.")
        raise SystemExit(1)

    for match_name in matches:
        process_match(match_name)

    print("\n[FINISHED] All matches processed.")
