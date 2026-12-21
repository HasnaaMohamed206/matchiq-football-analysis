import re
import csv
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize


# =========================
# Paths
# =========================

FEATURES_ROOT = Path("outputs/team_classification/features")
OUTPUT_ROOT = Path("outputs/team_classification/clusters")

N_CLUSTERS = 2
RANDOM_STATE = 42

def natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]

# =========================
# Process One Match
# =========================

def process_match(match_name):

    print(f"\n[INFO] Clustering match: {match_name}")

    input_csv = FEATURES_ROOT / match_name / "player_features.csv"

    output_dir = OUTPUT_ROOT / match_name
    output_dir.mkdir(parents=True, exist_ok=True)

    output_csv = output_dir / "crop_team_predictions.csv"

    if not input_csv.exists():
        print(f"[ERROR] Features file not found: {input_csv}")
        return

    # Read feature data
    with open(input_csv, "r", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    if len(rows) < N_CLUSTERS:
        print("[ERROR] Not enough samples for clustering.")
        return

    # Extract the 512 feature columns
    feature_columns = [
        f"feature_{index}" for index in range(512)
    ]

    features = np.array(
        [
            [float(row[column]) for column in feature_columns]
            for row in rows
        ],
        dtype=np.float32
    )

    # Normalize feature vectors
    features = normalize(features, norm="l2")

    print(f"[INFO] Number of crops: {len(features)}")
    print(f"[INFO] Feature shape: {features.shape}")

    # K-Means clustering
    kmeans = KMeans(
        n_clusters=N_CLUSTERS,
        random_state=RANDOM_STATE,
        n_init=10
    )

    cluster_labels = kmeans.fit_predict(features)

    # Add cluster assignment to each crop
    for row, cluster_id in zip(rows, cluster_labels):
        row["team_cluster"] = int(cluster_id)

    # Save predictions
    fieldnames = list(rows[0].keys())

    with open(output_csv, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Print cluster statistics
    unique, counts = np.unique(cluster_labels, return_counts=True)

    print("\n[RESULTS]")
    for cluster_id, count in zip(unique, counts):
        print(f"Cluster {cluster_id}: {count} crops")

    print(f"\n[DONE] Results saved to: {output_csv}")


# =========================
# Main
# =========================

if __name__ == "__main__":

    if not FEATURES_ROOT.exists():
        print(f"[ERROR] Features directory not found: {FEATURES_ROOT}")
        raise SystemExit(1)

    matches = sorted(
        [path.name for path in FEATURES_ROOT.iterdir()
        if path.is_dir()] , key=natural_key
    )

    if not matches:
        print("[ERROR] No match folders found.")
        raise SystemExit(1)

    for match_name in matches:
        process_match(match_name)

    print("\n[FINISHED] Team clustering completed.")
