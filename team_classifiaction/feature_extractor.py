import re
import csv
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


# =========================
# Paths
# =========================

CROPS_ROOT = Path("outputs/team_classification/crops")
FEATURES_ROOT = Path("outputs/team_classification/features")

BATCH_SIZE = 32
IMAGE_SIZE = 224

def natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]

# =========================
# Device
# =========================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"[INFO] Using device: {DEVICE}")


# =========================
# Image Transformation
# =========================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# =========================
# Load ResNet18
# =========================

def load_model():

    weights = models.ResNet18_Weights.DEFAULT

    resnet = models.resnet18(weights=weights)

    # Remove the final classification layer
    feature_model = nn.Sequential(
        *list(resnet.children())[:-1]
    )

    feature_model.to(DEVICE)
    feature_model.eval()

    return feature_model


# =========================
# Extract Features
# =========================

def extract_batch_features(model, image_paths):

    images = []

    for image_path in image_paths:
        image = Image.open(image_path).convert("RGB")
        image_tensor = transform(image)
        images.append(image_tensor)

    batch = torch.stack(images).to(DEVICE)

    with torch.no_grad():
        features = model(batch)

    # Shape: (batch_size, 512, 1, 1)
    features = features.squeeze(-1).squeeze(-1)

    return features.cpu().numpy()


# =========================
# Process One Match
# =========================

def process_match(match_name, model):

    print(f"\n[INFO] Processing match: {match_name}")

    metadata_path = CROPS_ROOT / match_name / "crop_metadata.csv"

    output_dir = FEATURES_ROOT / match_name
    output_dir.mkdir(parents=True, exist_ok=True)

    output_csv = output_dir / "player_features.csv"

    if not metadata_path.exists():
        print(f"[ERROR] Metadata not found: {metadata_path}")
        return

    with open(metadata_path, "r", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        metadata = list(reader)

    if not metadata:
        print("[WARNING] No jersey crops found.")
        return

    feature_rows = []

    for start in range(0, len(metadata), BATCH_SIZE):

        batch_metadata = metadata[start:start + BATCH_SIZE]

        valid_metadata = []
        image_paths = []

        for row in batch_metadata:

            image_path = Path(row["crop_path"])

            if not image_path.exists():
                print(f"[WARNING] Image not found: {image_path}")
                continue

            try:
                # Verify that the image can be opened
                with Image.open(image_path) as image:
                    image.verify()

                valid_metadata.append(row)
                image_paths.append(image_path)

            except Exception as error:
                print(f"[WARNING] Invalid image {image_path}: {error}")

        if not image_paths:
            continue

        try:
            features = extract_batch_features(model, image_paths)

        except Exception as error:
            print(f"[ERROR] Batch failed: {error}")
            continue

        for row, feature_vector in zip(valid_metadata, features):

            output_row = {
                "frame": row["frame"],
                "image": row["image"],
                "track_id": row["track_id"],
                "crop_path": row["crop_path"]
            }

            for index, value in enumerate(feature_vector):
                output_row[f"feature_{index}"] = round(float(value), 6)

            feature_rows.append(output_row)

        print(
            f"[INFO] Processed "
            f"{min(start + BATCH_SIZE, len(metadata))}/{len(metadata)} crops"
        )

    if not feature_rows:
        print("[ERROR] No features were extracted.")
        return

    # Save features to CSV
    fieldnames = [
        "frame",
        "image",
        "track_id",
        "crop_path"
    ] + [
        f"feature_{index}" for index in range(512)
    ]

    with open(output_csv, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(feature_rows)

    print(f"[DONE] Extracted {len(feature_rows)} feature vectors.")
    print(f"[SAVED] {output_csv}")


# =========================
# Main
# =========================

if __name__ == "__main__":

    if not CROPS_ROOT.exists():
        print(f"[ERROR] Crops directory not found: {CROPS_ROOT}")
        raise SystemExit(1)

    model = load_model()

    matches = sorted(
        [path.name for path in CROPS_ROOT.iterdir() if path.is_dir()] , key=natural_key
    )

    if not matches:
        print("[ERROR] No match folders found.")
        raise SystemExit(1)

    for match_name in matches:
        process_match(match_name, model)

    print("\n[FINISHED] Feature extraction completed.")