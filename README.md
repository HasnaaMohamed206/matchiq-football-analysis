# MatchIQ: Automated Football Match Video Analysis System

An end-to-end computer vision framework for automated tactical and physical analysis of football match broadcast footage.

## Abstract

MatchIQ processes raw football match videos and produces structured spatio-temporal analytics through an integrated deep learning and geometric vision pipeline. The system detects players and the ball using YOLO11, maintains persistent player identities across frames using ByteTrack, assigns players to their respective teams via ResNet18 feature embeddings and K-Means clustering, and maps image-space coordinates onto a metric pitch plane using homography transformation. From these calibrated trajectories, MatchIQ derives real-world match metrics—including team possession, distance covered, positional heatmaps, and team formations—exported as annotated videos, structured CSV datasets, PDF summary reports, and an interactive analytical dashboard.

## Objectives

1. Automate the extraction of player and ball detections from standard broadcast football footage.
2. Maintain consistent player identity tracking across consecutive video frames.
3. Perform unsupervised team classification from jersey appearance without manual color calibration.
4. Transform pixel-space detections into metric pitch coordinates for quantitative spatial analysis.
5. Generate reproducible visual and tabular match reports for coaching and performance review.

## Methodology

### 1. Video Preprocessing
Input broadcast videos (`.mp4`/`.avi`) are decoded using OpenCV/FFmpeg and sampled at a fixed temporal rate of 5 frames per second to balance temporal continuity with computational efficiency. Each extracted frame is resized to a standardized resolution of `1280 × 720` pixels prior to inference.

### 2. Object Detection (YOLO11)
A YOLO11 object detector (`yolo11s`) is applied to each sampled frame to localize persons and the sports ball. Inference is performed at an input resolution of `1280` pixels with a confidence threshold of `0.25` to improve recall on small, distant targets such as the ball. Detections are filtered to relevant classes and serialized into structured JSON annotations for downstream processing.

### 3. Multi-Object Tracking (ByteTrack)
Detected player bounding boxes are associated across frames using ByteTrack, which combines high- and low-confidence detections with Kalman filtering and IoU-based assignment to preserve stable track identifiers (`track_id`) under partial occlusion and rapid player motion.

### 4. Team Classification (ResNet18 + K-Means)
To operate independently of tracking, jersey crops are extracted from the upper-torso region of each detected player bounding box to minimize background pitch interference. A pretrained ResNet18 backbone (with its classification head removed) extracts 512-dimensional appearance embeddings for each crop. K-Means clustering (`k = 2`) partitions these embeddings into two teams, and temporal majority voting stabilizes each player's team assignment across their track history.

### 5. Field Mapping (Homography)
A projective homography transformation maps player footpoints from image pixel coordinates to standardized metric pitch coordinates (in meters). This enables physically meaningful measurements of distance, velocity, and spatial distribution independent of camera perspective distortion.

### 6. Analytics and Reporting
Calibrated trajectories are aggregated to compute:
- **Ball Possession (%):** Estimated from proximity between the detected ball and tracked players over time.
- **Distance Covered (m):** Cumulative Euclidean displacement of each tracked player on the calibrated pitch plane.
- **Heatmaps:** Spatial density distributions visualizing player movement intensity across the pitch.
- **Team Positioning and Formation:** Average player centroids grouped by team to characterize tactical shape.

Outputs are exported as annotated video overlays (displaying track IDs and team colors), CSV data tables, PDF summary reports, and an interactive dashboard interface.

## Dataset

Experiments were conducted using broadcast football match clips sourced from the **DFL – Bundesliga** dataset on Kaggle. Clips represent standard wide-angle tactical views at approximately 30 seconds each, providing representative conditions including camera panning, player occlusion, varying illumination, and small-object ball motion.

## Technologies Used

| Component | Technology |
|---|---|
| Language | Python 3.x |
| Object Detection | Ultralytics YOLO11 |
| Multi-Object Tracking | ByteTrack (Supervision) |
| Feature Extraction | PyTorch, Torchvision (ResNet18) |
| Clustering | Scikit-learn (K-Means) |
| Video & Image Processing | OpenCV, NumPy, Pillow |
| Reporting & Visualization | CSV, PDF generation, Interactive Dashboard |

## Installation

```bash
pip install ultralytics supervision torch torchvision scikit-learn opencv-python numpy pillow
```

## Limitations and Future Work

- **Domain-Specific Fine-Tuning:** Fine-tuning YOLO11 on annotated football datasets distinguishing `player`, `goalkeeper`, `referee`, and `ball` classes to improve ball recall and role separation.
- **Automated Camera Calibration:** Replacing manual/static homography correspondence points with deep keypoint detection for dynamic broadcast camera movement.
- **Player Identification:** Incorporating jersey number recognition (OCR) and re-identification features to preserve long-term player identities across camera cuts and extended occlusions.
- **Quantitative Evaluation:** Benchmarking detection, tracking, and game-state reconstruction accuracy against standardized evaluation metrics such as mAP, HOTA, and GS-HOTA.

## References

1. Jocher, G., Qiu, J., & Chaurasia, A. *Ultralytics YOLO11*. https://github.com/ultralytics/ultralytics
2. Zhang, Y., et al. (2022). *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*. European Conference on Computer Vision (ECCV).
3. He, K., et al. (2016). *Deep Residual Learning for Image Recognition*. IEEE Conference on Computer Vision and Pattern Recognition (CVPR).
4. DFL Deutsche Fußball Liga. *DFL – Bundesliga Data Shootout Dataset*. Kaggle.

## License

This project is released for academic and research purposes.
