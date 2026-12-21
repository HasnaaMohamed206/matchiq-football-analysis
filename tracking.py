
import re
import cv2
import csv
from pathlib import Path
from collections import defaultdict
from ultralytics import YOLO

# Project paths
MODEL_PATH = "yolo11s.pt"
FRAMES_DIR = Path("outputs/frames")
OUTPUT_DIR = Path("outputs/tracking")

CONFIDENCE = 0.25
TRACKER_CONFIG = "custom_botsort.yaml"

def natural_key(path: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]

# Load pretrained YOLO model
model = YOLO(MODEL_PATH)


def process_match(match_dir):

    match_name = match_dir.name
    save_dir = OUTPUT_DIR / match_name
    images_dir = save_dir / "annotated_frames"

    images_dir.mkdir(parents=True, exist_ok=True)

    tracker_data = defaultdict(lambda: {
        "frames": 0,
        "first_frame": None,
        "last_frame": None,
        "total_distance_px": 0.0,
        "previous_center": None
    })

    detection_rows = []
    image_paths = sorted(match_dir.glob("*.jpg"), key=natural_key)

    print(f"\nProcessing {match_name}: {len(image_paths)} frames")

    for frame_index, image_path in enumerate(image_paths):

        frame = cv2.imread(str(image_path))

        if frame is None:
            continue

        results = model.track(
            frame,
            persist=True,
            tracker=TRACKER_CONFIG,
            imgsz=1280,  
            classes=[0, 32],
            conf=CONFIDENCE,
            verbose=False
        )

        result = results[0]
        annotated = result.plot()

        if result.boxes is not None and result.boxes.id is not None:

            boxes = result.boxes.xyxy.cpu().numpy()
            ids = result.boxes.id.int().cpu().tolist()
            classes = result.boxes.cls.int().cpu().tolist()
            confidences = result.boxes.conf.cpu().tolist()

            for box, track_id, class_id, confidence in zip(
                boxes, ids, classes, confidences
            ):

                x1, y1, x2, y2 = box

                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2

                label = model.names[class_id]

                detection_rows.append([
                    frame_index,
                    image_path.name,
                    track_id,
                    label,
                    round(float(confidence), 3),
                    round(float(x1), 2),
                    round(float(y1), 2),
                    round(float(x2), 2),
                    round(float(y2), 2),
                    round(float(center_x), 2),
                    round(float(center_y), 2)
                ])

                # Analyze players only
                if class_id == 0:

                    data = tracker_data[track_id]

                    data["frames"] += 1

                    if data["first_frame"] is None:
                        data["first_frame"] = frame_index

                    data["last_frame"] = frame_index

                    current_center = (center_x, center_y)

                    if data["previous_center"] is not None:

                        old_x, old_y = data["previous_center"]

                        distance = (
                            (center_x - old_x) ** 2
                            + (center_y - old_y) ** 2
                        ) ** 0.5

                        data["total_distance_px"] += distance

                    data["previous_center"] = current_center

        cv2.imwrite(
            str(images_dir / image_path.name),
            annotated
        )

    # Save frame-level detections
    with open(
        save_dir / "tracking_detections.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "frame",
            "image",
            "track_id",
            "class",
            "confidence",
            "x1",
            "y1",
            "x2",
            "y2",
            "center_x",
            "center_y"
        ])

        writer.writerows(detection_rows)

    # Save player statistics
    with open(
        save_dir / "player_statistics.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "player_id",
            "frames_detected",
            "first_frame",
            "last_frame",
            "total_distance_pixels"
        ])

        for player_id, data in sorted(tracker_data.items()):

            writer.writerow([
                player_id,
                data["frames"],
                data["first_frame"],
                data["last_frame"],
                round(data["total_distance_px"], 2)
            ])

    print(f"[DONE] {match_name}")
    print(f"Players tracked: {len(tracker_data)}")
    print(f"Results saved to: {save_dir}")


if __name__ == "__main__":

    matches = sorted(FRAMES_DIR.iterdir(), key=natural_key)

    for match_dir in matches:

        if match_dir.is_dir():
            process_match(match_dir)

    print("\nAll matches processed successfully!")