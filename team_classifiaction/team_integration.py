import re
import csv
from pathlib import Path


# =====================================
# Paths
# =====================================

TRACKING_ROOT = Path("outputs/tracking")

ASSIGNMENTS_ROOT = Path(
    "outputs/team_classification/final"
)

OUTPUT_ROOT = Path(
    "outputs/team_classification/integrated"
)


def natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]

# =====================================
# Load Team Assignments
# =====================================

def load_team_assignments(csv_path):

    assignments = {}

    with open(csv_path, "r", encoding="utf-8-sig") as file:

        reader = csv.DictReader(file)

        for row in reader:

            track_id = row["track_id"]

            assignments[track_id] = {
                "team_id": row["team_cluster"],
                "voting_confidence": row["voting_confidence"]
            }

    return assignments


# =====================================
# Integrate Tracking With Teams
# =====================================

def integrate_match(match_name):

    print(f"\n[INFO] Integrating match: {match_name}")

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
    output_dir.mkdir(parents=True, exist_ok=True)

    output_csv = output_dir / "tracking_with_teams.csv"

    # Check input files
    if not tracking_csv.exists():
        print(f"[ERROR] Tracking file not found: {tracking_csv}")
        return

    if not assignments_csv.exists():
        print(f"[ERROR] Assignments file not found: {assignments_csv}")
        return

    # Load team assignments
    assignments = load_team_assignments(assignments_csv)

    # Read tracking detections
    with open(tracking_csv, "r", encoding="utf-8-sig") as file:

        reader = csv.DictReader(file)

        if not reader.fieldnames:
            print("[ERROR] Tracking CSV has no headers.")
            return

        fieldnames = list(reader.fieldnames)
        tracking_rows = list(reader)

    # Add new columns
    output_fieldnames = fieldnames + [
        "team_id",
        "team_vote_confidence"
    ]

    matched_players = set()
    unknown_players = set()

    # Merge team information
    for row in tracking_rows:

        row["team_id"] = ""
        row["team_vote_confidence"] = ""

        # Assign teams only to players
        if row.get("class") != "person":
            continue

        track_id = row.get("track_id", "")

        team_info = assignments.get(track_id)

        if team_info is None:
            unknown_players.add(track_id)
            continue

        row["team_id"] = team_info["team_id"]
        row["team_vote_confidence"] = (
            team_info["voting_confidence"]
        )

        matched_players.add(track_id)

    # Save integrated CSV
    with open(output_csv, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=output_fieldnames
        )

        writer.writeheader()
        writer.writerows(tracking_rows)

    # Statistics
    total_detections = len(tracking_rows)

    total_players = sum(
        1 for row in tracking_rows
        if row.get("class") == "person"
    )

    print("\n[RESULTS]")
    print(f"Total detections: {total_detections}")
    print(f"Player detections: {total_players}")
    print(f"Assigned players: {len(matched_players)}")
    print(f"Unassigned track IDs: {len(unknown_players)}")

    print(f"\n[DONE] Saved to: {output_csv}")


# =====================================
# Main
# =====================================

if __name__ == "__main__":

    if not TRACKING_ROOT.exists():
        print("[ERROR] Tracking directory not found.")
        raise SystemExit(1)

    matches = sorted(
        [path.name
        for path in TRACKING_ROOT.iterdir()
        if path.is_dir()] , key=natural_key
    )

    if not matches:
        print("[ERROR] No tracking match folders found.")
        raise SystemExit(1)

    for match_name in matches:
        integrate_match(match_name)

    print("\n[FINISHED] Team integration completed.")
