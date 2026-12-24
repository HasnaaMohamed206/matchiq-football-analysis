"""
homography_transform.py

Perspective Transformation -> Image Warping -> Image Stitching -> Final Output

Works with feature_matching.py:
    H maps points from the PREVIOUS image into the CURRENT image.

Install:
    pip install opencv-python numpy

Example:
    python homography_transform.py \
        --image1 frame_00001.jpg \
        --image2 frame_00002.jpg \
        --output outputs/homography_transform
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

# Reuse the feature detection and matching pipeline already implemented.
from feature_matching import (
    detect_features,
    match_features,
    estimate_homography,
)


def perspective_transform(
    image: np.ndarray,
    H: np.ndarray,
    output_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """
    Apply a perspective transformation to an image.

    H maps coordinates in image -> destination coordinates.
    output_size is (width, height).
    """
    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")
    if H is None or H.shape != (3, 3) or not np.isfinite(H).all():
        raise ValueError("A valid 3x3 homography matrix is required.")

    if output_size is None:
        output_size = (image.shape[1], image.shape[0])

    return cv2.warpPerspective(
        image,
        H,
        output_size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def _image_corners(image: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Return the four image corners after applying a transformation."""
    height, width = image.shape[:2]
    corners = np.float32([
        [0, 0],
        [width, 0],
        [width, height],
        [0, height],
    ]).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(corners, transform)


def stitch_images(
    image_previous: np.ndarray,
    image_current: np.ndarray,
    H_previous_to_current: np.ndarray,
    max_canvas_pixels: int = 80_000_000,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Stitch two images using a homography.

    The previous image is warped into the current image's coordinate system.
    Returns:
        panorama: stitched result
        warped_previous: previous image warped onto the panorama canvas
    """
    if image_previous is None or image_current is None:
        raise ValueError("Both input images are required.")
    if H_previous_to_current is None:
        raise ValueError("Cannot stitch images without a valid homography.")

    # Find where both images will lie after transformation.
    previous_corners = _image_corners(image_previous, H_previous_to_current)

    h_current, w_current = image_current.shape[:2]
    current_corners = np.float32([
        [0, 0],
        [w_current, 0],
        [w_current, h_current],
        [0, h_current],
    ]).reshape(-1, 1, 2)

    all_corners = np.concatenate((previous_corners, current_corners), axis=0)
    if not np.isfinite(all_corners).all():
        raise ValueError("Homography produced invalid image corner coordinates.")

    x_min, y_min = np.floor(all_corners.min(axis=0).ravel()).astype(int)
    x_max, y_max = np.ceil(all_corners.max(axis=0).ravel()).astype(int)

    canvas_width = int(x_max - x_min)
    canvas_height = int(y_max - y_min)

    if canvas_width <= 0 or canvas_height <= 0:
        raise ValueError("Calculated panorama canvas has invalid dimensions.")
    if canvas_width * canvas_height > max_canvas_pixels:
        raise ValueError(
            "Panorama canvas is too large. The homography may be inaccurate "
            "or the two images may not overlap correctly."
        )

    # Translation moves potentially negative coordinates into the canvas.
    translation = np.array([
        [1.0, 0.0, -x_min],
        [0.0, 1.0, -y_min],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    panorama_size = (canvas_width, canvas_height)

    warped_previous = cv2.warpPerspective(
        image_previous,
        translation @ H_previous_to_current,
        panorama_size,
        flags=cv2.INTER_LINEAR,
    )

    # Place the current image on the same canvas.
    panorama = np.zeros(
        (canvas_height, canvas_width, 3),
        dtype=np.uint8,
    )
    current_x = -x_min
    current_y = -y_min
    panorama[
        current_y:current_y + h_current,
        current_x:current_x + w_current
    ] = image_current

    # Build masks to distinguish real image pixels from the black background.
    previous_mask_source = np.full(
        image_previous.shape[:2], 255, dtype=np.uint8
    )
    warped_previous_mask = cv2.warpPerspective(
        previous_mask_source,
        translation @ H_previous_to_current,
        panorama_size,
        flags=cv2.INTER_NEAREST,
    )

    current_mask = np.zeros(
        (canvas_height, canvas_width), dtype=np.uint8
    )
    current_mask[
        current_y:current_y + h_current,
        current_x:current_x + w_current
    ] = 255

    previous_valid = warped_previous_mask > 0
    current_valid = current_mask > 0
    overlap = previous_valid & current_valid

    # Copy pixels that exist in only one image.
    only_previous = previous_valid & ~current_valid
    only_current = current_valid & ~previous_valid
    panorama[only_previous] = warped_previous[only_previous]
    panorama[only_current] = image_current[
        np.clip(np.where(only_current)[0] - current_y, 0, h_current - 1),
        np.clip(np.where(only_current)[1] - current_x, 0, w_current - 1),
    ]

    # Average pixels in the overlap to reduce a hard seam.
    if np.any(overlap):
        blended = (
            warped_previous[overlap].astype(np.float32)
            + panorama[overlap].astype(np.float32)
        ) / 2.0
        panorama[overlap] = np.clip(blended, 0, 255).astype(np.uint8)

    return panorama, warped_previous


def process_image_pair(
    image1_path: Path,
    image2_path: Path,
    output_dir: Path,
) -> dict:
    """Run feature matching, estimate H, warp and stitch the two images."""
    image_previous = cv2.imread(str(image1_path))
    image_current = cv2.imread(str(image2_path))

    if image_previous is None:
        raise FileNotFoundError(f"Could not read image: {image1_path}")
    if image_current is None:
        raise FileNotFoundError(f"Could not read image: {image2_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Detect and match features using feature_matching.py.
    kp_previous, desc_previous = detect_features(image_previous)
    kp_current, desc_current = detect_features(image_current)
    good_matches = match_features(desc_previous, desc_current)

    # 2. Estimate the homography: previous frame -> current frame.
    H, info, inlier_mask = estimate_homography(
        kp_previous,
        kp_current,
        good_matches,
    )

    if H is None:
        raise RuntimeError(
            "Homography estimation failed: "
            f"{info.get('reason', 'unknown reason')}. "
            "Try frames with more shared static background/field features."
        )

    # 3. Perspective transformation (same dimensions as current frame).
    warped = perspective_transform(
        image_previous,
        H,
        output_size=(image_current.shape[1], image_current.shape[0]),
    )

    # 4. Stitch both frames on a canvas large enough for both.
    panorama, warped_on_canvas = stitch_images(
        image_previous,
        image_current,
        H,
    )

    # Save outputs.
    matrix_path = output_dir / "homography_matrix.txt"
    warped_path = output_dir / "warped_previous.jpg"
    panorama_path = output_dir / "final_stitched_output.jpg"

    np.savetxt(matrix_path, H, fmt="%.10f")
    if not cv2.imwrite(str(warped_path), warped):
        raise IOError(f"Could not save: {warped_path}")
    if not cv2.imwrite(str(panorama_path), panorama):
        raise IOError(f"Could not save: {panorama_path}")

    # Save a compact side-by-side diagnostic image.
    match_visualization = cv2.drawMatches(
        image_previous,
        kp_previous,
        image_current,
        kp_current,
        good_matches,
        None,
        matchesMask=(
            inlier_mask.ravel().astype(int).tolist()
            if inlier_mask is not None else None
        ),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    matches_path = output_dir / "feature_matches_inliers.jpg"
    cv2.imwrite(str(matches_path), match_visualization)

    print("\n--- Homography Transformation Results ---")
    print(f"Status: {info['reason']}")
    print(f"Good matches: {info['good_matches']}")
    print(f"RANSAC inliers: {info['inliers']}")
    print(f"Inlier ratio: {info['inlier_ratio']:.3f}")
    print("\nHomography matrix (previous -> current):")
    print(H)
    print(f"\nPerspective-warped image: {warped_path}")
    print(f"Final stitched output: {panorama_path}")
    print(f"Feature matches: {matches_path}")

    return {
        "homography": H,
        "info": info,
        "warped_image": warped_path,
        "panorama": panorama_path,
        "matches_visualization": matches_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Perspective transformation, image warping and stitching"
    )
    parser.add_argument("--image1", type=Path, required=True,
                        help="Previous frame/image")
    parser.add_argument("--image2", type=Path, required=True,
                        help="Current frame/image")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/homography_transform"),
        help="Directory for generated outputs",
    )
    args = parser.parse_args()

    process_image_pair(args.image1, args.image2, args.output)


if __name__ == "__main__":
    main()
