import json
import re
from pathlib import Path
from ultralytics import YOLO

FRAMES_ROOT = Path("outputs/frames")
DETECT_ROOT = Path("outputs/detect")
JSON_ROOT = Path("outputs/detections")

# yolo11s.pt is better for distant players and ball; use yolo11n.pt for faster CPU inference
model = YOLO("yolo11s.pt")  # auto-downloads on first run

# COCO classes: 0 = person, 32 = sports ball
TARGET_CLASSES = [0, 32]


def natural_key(path: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


def detect_folder(frames_dir: Path):
    out_json = JSON_ROOT / f"{frames_dir.name}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)

    results = model.predict(
        source=str(frames_dir),
        classes=TARGET_CLASSES,
        conf=0.25,
        imgsz=1280,
        save=True,
        project=str(DETECT_ROOT.resolve()),
        name=frames_dir.name,
        exist_ok=True,
        stream=True,
        verbose=False,
    )

    all_detections = []
    for r in results:
        boxes = []
        for b in r.boxes:
            cls_id = int(b.cls[0])
            boxes.append({
                "class_id": cls_id,
                "class_name": model.names[cls_id],
                "conf": round(float(b.conf[0]), 4),
                "bbox": [round(x, 1) for x in b.xyxy[0].tolist()],  # [x1, y1, x2, y2]
            })
        all_detections.append({
            "frame": Path(r.path).name,
            "detections": boxes,
        })

    out_json.write_text(json.dumps(all_detections, indent=2), encoding="utf-8")
    print(f"[DONE] {frames_dir.name} -> {len(all_detections)} frames | saved to {out_json}")


if __name__ == "__main__":
    folders = sorted([p for p in FRAMES_ROOT.iterdir() if p.is_dir()], key=natural_key)
    if not folders:
        print(f"[ERROR] No frame folders found in {FRAMES_ROOT}")
    else:
        print(f"[INFO] Found {len(folders)} video folders")
        for folder in folders:
            detect_folder(folder)