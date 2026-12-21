import re
import csv
from pathlib import Path
from collections import defaultdict, Counter


# =========================
# Paths
# =========================

CLUSTERS_ROOT = Path("outputs/team_classification/clusters")
OUTPUT_ROOT = Path("outputs/team_classification/final")


def natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]

# =========================
# Process One Match
# =========================

def process_match(match_name):

    print(f"\n[INFO] Assigning teams: {match_name}")

    input_csv = (
        CLUSTERS_ROOT
        / match_name
        / "crop_team_predictions.csv"
    )

    output_dir = OUTPUT_ROOT / match_name
    output_dir.mkdir(parents=True, exist_ok=True)

    output_csv = output_dir / "player_team_assignments.csv"

    if not input_csv.exists():
        print(f"[ERROR] Predictions file not found: {input_csv}")
        return

    # Read predictions
    with open(input_csv, "r", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    if not rows:
        print("[WARNING] No predictions found.")
        return

    # Group predictions by track_id
    player_predictions = defaultdict(list)

    for row in rows:

        track_id = row["track_id"]
        cluster_id = int(row["team_cluster"])

        player_predictions[track_id].append(cluster_id)

    # Majority Voting
    final_assignments = []

    for track_id, predictions in player_predictions.items():

        counts = Counter(predictions)

        most_common = counts.most_common()

        # Handle ties
        if len(most_common) > 1 and most_common[0][1] == most_common[1][1]:
            print(
                f"[WARNING] Tie for player {track_id}. "
                "Using the first encountered cluster."
            )

        final_team = most_common[0][0]

        total_predictions = len(predictions)
        confidence = most_common[0][1] / total_predictions

        final_assignments.append({
            "track_id": track_id,
            "team_cluster": final_team,
            "total_crops": total_predictions,
            "team_votes": most_common[0][1],
            "voting_confidence": round(confidence, 4)
        })

    # Save final assignments
    fieldnames = [
        "track_id",
        "team_cluster",
        "total_crops",
        "team_votes",
        "voting_confidence"
    ]

    with open(output_csv, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(final_assignments)

    # Statistics
    team_counts = Counter(
        row["team_cluster"] for row in final_assignments
    )

    print("\n[RESULTS]")
    print(f"Total players: {len(final_assignments)}")

    for team_id, count in sorted(team_counts.items()):
        print(f"Team {team_id}: {count} players")

    print(f"\n[DONE] Saved to: {output_csv}")


# =========================
# Main
# =========================

if __name__ == "__main__":

    if not CLUSTERS_ROOT.exists():
        print(f"[ERROR] Clusters directory not found: {CLUSTERS_ROOT}")
        raise SystemExit(1)

    matches = sorted(
        [path.name for path in CLUSTERS_ROOT.iterdir()
        if path.is_dir()] , key=natural_key
    )

    if not matches:
        print("[ERROR] No match folders found.")
        raise SystemExit(1)

    for match_name in matches:
        process_match(match_name)

    print("\n[FINISHED] Team assignment completed.")
