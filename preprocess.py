import re
import cv2
from pathlib import Path

DATA_DIR = Path("data")              
OUT_DIR = Path("outputs/frames")
TARGET_FPS = 5
RESIZE_TO = (1280, 720)  # (width, height)


def natural_key(path: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


def extract_frames(video_path: Path):
    safe_name = video_path.stem.replace(" ", "_").replace("(", "").replace(")", "")
    save_dir = OUT_DIR / safe_name
    save_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[ERROR] Failed to open video: {video_path}")
        return

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(video_fps / TARGET_FPS))

    idx, saved = 0, 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            frame = cv2.resize(frame, RESIZE_TO)
            cv2.imwrite(str(save_dir / f"frame_{saved:05d}.jpg"), frame)
            saved += 1
        idx += 1

    cap.release()
    print(f"[DONE] {video_path.name} -> {saved} frames saved to {save_dir}")


if __name__ == "__main__":
    videos = sorted(DATA_DIR.glob("*.mp4"), key=natural_key)
    if not videos:
        print(f"[ERROR] No .mp4 files found in {DATA_DIR}")
    else:
        print(f"[INFO] Found {len(videos)} videos")
        for v in videos:
            extract_frames(v)