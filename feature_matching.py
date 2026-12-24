"""
feature_matching.py

Feature Detection -> Feature Matching -> RANSAC -> Homography Matrix

Purpose:
    Estimate image-to-image motion between consecutive football broadcast frames.

Important:
    The homography produced here maps points from the PREVIOUS IMAGE
    into the CURRENT IMAGE. It is NOT, by itself, a pitch-coordinate
    homography (image pixels -> meters on the football pitch).

Install:
    pip install opencv-python numpy

Examples:
    python feature_matching.py --image1 frame_00001.jpg --image2 frame_00002.jpg
    python feature_matching.py --video match.mp4 --output outputs/feature_matching
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


# ------------------------- Configuration -------------------------

MAX_FEATURES = 3000
RATIO_TEST = 0.75
RANSAC_REPROJECTION_THRESHOLD = 4.0
MIN_GOOD_MATCHES = 12
MIN_INLIERS = 10
MIN_INLIER_RATIO = 0.25


# ------------------------- Feature Detection -------------------------

def detect_features(
    image: np.ndarray,
    max_features: int = MAX_FEATURES
):
    """Detect ORB keypoints and compute descriptors."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(
        nfeatures=max_features,
        scaleFactor=1.2,
        nlevels=8,
        edgeThreshold=15,
        patchSize=31,
        fastThreshold=12
    )

    keypoints, descriptors = orb.detectAndCompute(gray, None)
    return keypoints, descriptors


# ------------------------- Feature Matching -------------------------

def match_features(
    descriptors_previous: Optional[np.ndarray],
    descriptors_current: Optional[np.ndarray],
    ratio: float = RATIO_TEST
):
    """Match ORB descriptors using Hamming distance and Lowe's ratio test."""
    if descriptors_previous is None or descriptors_current is None:
        return []

    if len(descriptors_previous) < 2 or len(descriptors_current) < 2:
        return []

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    knn_matches = matcher.knnMatch(
        descriptors_previous,
        descriptors_current,
        k=2
    )

    good_matches = []
    for pair in knn_matches:
        if len(pair) != 2:
            continue

        first, second = pair
        if first.distance < ratio * second.distance:
            good_matches.append(first)

    return good_matches


# ------------------------- RANSAC + Homography -------------------------

def estimate_homography(
    keypoints_previous,
    keypoints_current,
    good_matches
):
    """
    Estimate transformation from previous-frame pixels to current-frame pixels.

    Returns:
        H: 3x3 matrix, or None if estimation is unreliable.
        info: quality information dictionary.
        inlier_mask: RANSAC inlier mask, or None.
    """
    if len(good_matches) < MIN_GOOD_MATCHES:
        return None, {
            "valid": False,
            "reason": "Not enough good matches",
            "good_matches": len(good_matches),
            "inliers": 0,
            "inlier_ratio": 0.0
        }, None

    points_previous = np.float32([
        keypoints_previous[m.queryIdx].pt for m in good_matches
    ]).reshape(-1, 1, 2)

    points_current = np.float32([
        keypoints_current[m.trainIdx].pt for m in good_matches
    ]).reshape(-1, 1, 2)

    H, inlier_mask = cv2.findHomography(
        points_previous,
        points_current,
        cv2.RANSAC,
        RANSAC_REPROJECTION_THRESHOLD
    )

    if H is None or inlier_mask is None:
        return None, {
            "valid": False,
            "reason": "RANSAC could not estimate homography",
            "good_matches": len(good_matches),
            "inliers": 0,
            "inlier_ratio": 0.0
        }, None

    inliers = int(inlier_mask.ravel().sum())
    inlier_ratio = inliers / max(len(good_matches), 1)

    # Reject singular or numerically unstable matrices.
    try:
        determinant = float(np.linalg.det(H))
        condition_number = float(np.linalg.cond(H))
    except np.linalg.LinAlgError:
        determinant = 0.0
        condition_number = float("inf")

    valid = (
        inliers >= MIN_INLIERS
        and inlier_ratio >= MIN_INLIER_RATIO
        and np.isfinite(H).all()
        and abs(determinant) > 1e-10
        and np.isfinite(condition_number)
        and condition_number < 1e12
    )

    info = {
        "valid": bool(valid),
        "reason": "OK" if valid else "Homography failed quality checks",
        "good_matches": len(good_matches),
        "inliers": inliers,
        "inlier_ratio": float(inlier_ratio),
        "determinant": determinant,
        "condition_number": condition_number
    }

    return (H if valid else None), info, inlier_mask


# ------------------------- Visualization -------------------------

def draw_feature_matches(
    image_previous,
    keypoints_previous,
    image_current,
    keypoints_current,
    good_matches,
    inlier_mask=None
):
    """Draw matches; RANSAC inliers are shown when a mask is available."""
    if inlier_mask is not None:
        matches_mask = inlier_mask.ravel().astype(int).tolist()
    else:
        matches_mask = None

    return cv2.drawMatches(
        image_previous,
        keypoints_previous,
        image_current,
        keypoints_current,
        good_matches,
        None,
        matchColor=(0, 255, 0),
        singlePointColor=(0, 0, 255),
        matchesMask=matches_mask,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )


def save_matrix(path: Path, H: np.ndarray):
    np.savetxt(path, H, fmt="%.10f")


# ------------------------- Two-Image Test -------------------------

def process_image_pair(image1_path: Path, image2_path: Path, output_dir: Path):
    image_previous = cv2.imread(str(image1_path))
    image_current = cv2.imread(str(image2_path))

    if image_previous is None:
        raise FileNotFoundError(f"Could not read: {image1_path}")
    if image_current is None:
        raise FileNotFoundError(f"Could not read: {image2_path}")

    kp_previous, desc_previous = detect_features(image_previous)
    kp_current, desc_current = detect_features(image_current)

    good_matches = match_features(desc_previous, desc_current)

    H, info, inlier_mask = estimate_homography(
        kp_previous,
        kp_current,
        good_matches
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    visualization = draw_feature_matches(
        image_previous,
        kp_previous,
        image_current,
        kp_current,
        good_matches,
        inlier_mask
    )

    match_image_path = output_dir / "feature_matches.jpg"
    cv2.imwrite(str(match_image_path), visualization)

    print("\n--- Feature Matching Results ---")
    print(f"Image 1 keypoints: {len(kp_previous)}")
    print(f"Image 2 keypoints: {len(kp_current)}")
    print(f"Good matches: {info['good_matches']}")
    print(f"RANSAC inliers: {info['inliers']}")
    print(f"Inlier ratio: {info['inlier_ratio']:.3f}")
    print(f"Status: {info['reason']}")

    if H is not None:
        matrix_path = output_dir / "homography_matrix.txt"
        save_matrix(matrix_path, H)
        print("\nHomography (previous image -> current image):")
        print(H)
        print(f"Matrix saved to: {matrix_path}")
    else:
        print("\nNo reliable homography was produced.")

    print(f"Match visualization saved to: {match_image_path}")

    return H, info


# ------------------------- Video Test -------------------------

def process_video(video_path: Path, output_dir: Path, every_n_frames: int = 1):
    """
    Estimate frame-to-frame image motion throughout a video.

    This is a diagnostic camera-motion estimate. It does not automatically
    recover pitch coordinates, and it should be reset after a broadcast cut.
    """
    if every_n_frames < 1:
        raise ValueError("every_n_frames must be >= 1")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "camera_motion.csv"
    match_dir = output_dir / "matches"
    match_dir.mkdir(parents=True, exist_ok=True)

    previous_frame = None
    previous_frame_index = None
    frame_index = -1
    rows = []

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            frame_index += 1
            if frame_index % every_n_frames != 0:
                continue

            if previous_frame is None:
                previous_frame = frame
                previous_frame_index = frame_index
                continue

            kp_previous, desc_previous = detect_features(previous_frame)
            kp_current, desc_current = detect_features(frame)

            good_matches = match_features(desc_previous, desc_current)

            H, info, inlier_mask = estimate_homography(
                kp_previous,
                kp_current,
                good_matches
            )

            rows.append({
                "previous_frame": previous_frame_index,
                "current_frame": frame_index,
                "valid": info["valid"],
                "good_matches": info["good_matches"],
                "inliers": info["inliers"],
                "inlier_ratio": info["inlier_ratio"],
                "reason": info["reason"],
                "h00": H[0, 0] if H is not None else "",
                "h01": H[0, 1] if H is not None else "",
                "h02": H[0, 2] if H is not None else "",
                "h10": H[1, 0] if H is not None else "",
                "h11": H[1, 1] if H is not None else "",
                "h12": H[1, 2] if H is not None else "",
                "h20": H[2, 0] if H is not None else "",
                "h21": H[2, 1] if H is not None else "",
                "h22": H[2, 2] if H is not None else ""
            })

            print(
                f"Frames {previous_frame_index}->{frame_index}: "
                f"{'VALID' if info['valid'] else 'INVALID'} | "
                f"matches={info['good_matches']} | "
                f"inliers={info['inliers']} | "
                f"ratio={info['inlier_ratio']:.2f}"
            )

            # Save a few diagnostic match images, not every frame.
            if len(rows) <= 10:
                visualization = draw_feature_matches(
                    previous_frame,
                    kp_previous,
                    frame,
                    kp_current,
                    good_matches,
                    inlier_mask
                )
                cv2.imwrite(
                    str(match_dir / f"matches_{frame_index:06d}.jpg"),
                    visualization
                )

            previous_frame = frame
            previous_frame_index = frame_index

    finally:
        capture.release()

    fieldnames = [
        "previous_frame", "current_frame", "valid",
        "good_matches", "inliers", "inlier_ratio", "reason",
        "h00", "h01", "h02", "h10", "h11", "h12",
        "h20", "h21", "h22"
    ]

    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nVideo processing finished.")
    print(f"Results CSV: {csv_path}")
    print(f"Diagnostic images: {match_dir}")


# ------------------------- Main -------------------------

def main():
    parser = argparse.ArgumentParser(
        description="ORB Feature Detection, Matching, RANSAC and Homography"
    )

    parser.add_argument("--image1", type=Path, help="Previous frame/image")
    parser.add_argument("--image2", type=Path, help="Current frame/image")
    parser.add_argument("--video", type=Path, help="Input football video")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/feature_matching")
    )
    parser.add_argument(
        "--every",
        type=int,
        default=1,
        help="Process every Nth video frame"
    )

    args = parser.parse_args()

    if args.video:
        if args.image1 or args.image2:
            parser.error("Use --video OR --image1 and --image2, not both.")
        process_video(args.video, args.output, args.every)

    elif args.image1 and args.image2:
        process_image_pair(args.image1, args.image2, args.output)

    else:
        parser.error(
            "Provide either --video VIDEO_PATH or "
            "--image1 IMAGE1_PATH --image2 IMAGE2_PATH."
        )


if __name__ == "__main__":
    main()
