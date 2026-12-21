import re
import csv
import cv2
from pathlib import Path

FRAMES_DIR = Path("outputs/frames")
TRACKING_DIR = Path("outputs/tracking")
OUTPUT_DIR = Path("outputs/team_classification/crops")

def natural_key(path: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]

def crop_jersey(frame, bbox):
    """
    Extract the upper torso region from a player's bounding box.
    """

    x1, y1, x2, y2 = map(int, bbox)

    height, width = frame.shape[:2]

    # Keep coordinates inside the image boundaries
    x1 = max(0, min(x1, width))
    x2 = max(0, min(x2, width))
    y1 = max(0, min(y1, height))
    y2 = max(0, min(y2, height))

    box_width = x2 - x1
    box_height = y2 - y1

    if box_width < 20 or box_height < 40:
        return None

    # Crop the upper torso region
    crop_x1 = int(x1 + box_width * 0.15)
    crop_x2 = int(x2 - box_width * 0.15)

    crop_y1 = int(y1 + box_height * 0.18)
    crop_y2 = int(y1 + box_height * 0.58)

    jersey_crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]

    if jersey_crop.size == 0:
        return None

    return jersey_crop


def process_match(match_name):

    print(f"\nProcessing match: {match_name}")

    frames_dir = FRAMES_DIR / match_name
    tracking_csv = TRACKING_DIR / match_name / "tracking_detections.csv"

    output_dir = OUTPUT_DIR / match_name
    output_dir.mkdir(parents=True, exist_ok=True)

    if not tracking_csv.exists():
        print(f"[ERROR] Tracking file not found: {tracking_csv}")
        return

    metadata_rows = []

    with open(tracking_csv, "r", encoding="utf-8-sig") as file:

        reader = csv.DictReader(file)

        for row in reader:

            # Players only, ignore the ball
            if row["class"] != "person":
                continue

            frame_name = row["image"]
            track_id = row["track_id"]

            frame_path = frames_dir / frame_name

            frame = cv2.imread(str(frame_path))

            if frame is None:
                continue

            bbox = [
                float(row["x1"]),
                float(row["y1"]),
                float(row["x2"]),
                float(row["y2"])
            ]

            jersey_crop = crop_jersey(frame, bbox)

            if jersey_crop is None:
                continue

            # Create a separate folder for each tracked player
            player_dir = output_dir / f"player_{track_id}"
            player_dir.mkdir(parents=True, exist_ok=True)

            crop_name = f"frame_{int(row['frame']):05d}.jpg"
            crop_path = player_dir / crop_name

            cv2.imwrite(str(crop_path), jersey_crop)

            metadata_rows.append([
                row["frame"],
                frame_name,
                track_id,
                str(crop_path)
            ])

    # Save crop metadata
    metadata_path = output_dir / "crop_metadata.csv"

    with open(metadata_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow([
            "frame",
            "image",
            "track_id",
            "crop_path"
        ])

        writer.writerows(metadata_rows)

    print(f"[DONE] {match_name}")
    print(f"Jersey crops: {len(metadata_rows)}")
    print(f"Saved to: {output_dir}")

if __name__ == "__main__":

    matches = sorted(
        [p for p in FRAMES_DIR.iterdir() if p.is_dir()],
        key=natural_key
    )

    if not matches:
        print("[ERROR] No frames found.")

    for match_dir in matches:
        process_match(match_dir.name)