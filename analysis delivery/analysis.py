import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

# ===================== الإعدادات العامة (لأي ماتش / كليب) =====================
INTEGRATED_DIR = Path(os.getenv("MATCHIQ_INTEGRATED_DIR", "outputs/team_classification/integrated"))
OUTPUT_DIR = Path(os.getenv("MATCHIQ_OUTPUT_DIR", "outputs/analysis"))
CONFIG_JSON = Path(os.getenv("MATCHIQ_CONFIG_JSON", "analysis/match_config.json"))

FPS = float(os.getenv("MATCHIQ_FPS", "1.0"))
DEFAULT_IMG_W = 1280.0
DEFAULT_IMG_H = 720.0

# أبعاد الملعب العمودي (العرض X=68، الطول Y=105 لفوق)
PITCH_W = 68.0
PITCH_L = 105.0

MAX_BALL_INTERP_GAP = 3
MAX_BALL_JUMP_PX = 550.0
POSSESSION_RADIUS_PX = 140.0
BUCKET_SECONDS = 60
MIN_BUCKET_FRAMES = 3

FLIP_ATTACK = {
    0: os.getenv("MATCHIQ_FLIP_T0", "false").lower() in ("1", "true", "yes"),
    1: os.getenv("MATCHIQ_FLIP_T1", "true").lower() in ("1", "true", "yes"),
}

DEFAULT_TEAM_STYLE = {
    0: {
        "label": os.getenv("MATCHIQ_T0_NAME", "Team 0"),
        "short": os.getenv("MATCHIQ_T0_SHORT", "T0"),
        "fill": "#FFFFFF",
        "edge": "#2B5B44",
        "text": "#1A1A1A",
        "gk": "#E85D04",
        "bar": os.getenv("MATCHIQ_T0_BAR", "#D0D7DE"),
    },
    1: {
        "label": os.getenv("MATCHIQ_T1_NAME", "Team 1"),
        "short": os.getenv("MATCHIQ_T1_SHORT", "T1"),
        "fill": "#FFFFFF",
        "edge": "#2B5B44",
        "text": "#1A1A1A",
        "gk": "#E85D04",
        "bar": os.getenv("MATCHIQ_T1_BAR", "#4A6FA5"),
    },
}


def load_team_style():
    style = {k: dict(v) for k, v in DEFAULT_TEAM_STYLE.items()}
    if CONFIG_JSON.exists():
        with open(CONFIG_JSON, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        for tid in (0, 1):
            t_cfg = cfg.get(str(tid)) or cfg.get(tid) or {}
            for key in ("label", "short", "fill", "edge", "text", "gk", "bar"):
                if key in t_cfg and t_cfg[key]:
                    style[tid][key] = t_cfg[key]
        if "flip_attack" in cfg:
            for tid in (0, 1):
                if str(tid) in cfg["flip_attack"]:
                    FLIP_ATTACK[tid] = bool(cfg["flip_attack"][str(tid)])
    return style


TEAM_STYLE = load_team_style()

HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "broadcast_heat",
    [
        (0.00, "#1D4E89"),
        (0.22, "#2ECC71"),
        (0.45, "#A3E635"),
        (0.68, "#FACC15"),
        (0.86, "#F97316"),
        (1.00, "#DC2626"),
    ],
)
# ==============================================================================


def to_vertical_pitch(x, y, img_w, img_h, flip_attack=False):
    py = np.clip((x / img_w) * PITCH_L, 0.0, PITCH_L)
    px = np.clip((y / img_h) * PITCH_W, 0.0, PITCH_W)
    if flip_attack:
        py = PITCH_L - py
        px = PITCH_W - px
    return float(px), float(py)


def draw_vertical_pitch(ax, striped=False, bg_color="#3D7E5C", stripe_color="#498E69", line_color="#FFFFFF"):
    ax.set_facecolor(bg_color)
    z = 3

    if striped:
        num_stripes = 10
        stripe_h = PITCH_L / num_stripes
        for i in range(num_stripes):
            color = stripe_color if i % 2 == 0 else bg_color
            ax.add_patch(
                patches.Rectangle((0, i * stripe_h), PITCH_W, stripe_h, facecolor=color, edgecolor="none", zorder=0)
            )

    lw = 1.6
    ax.plot([0, PITCH_W, PITCH_W, 0, 0], [0, 0, PITCH_L, PITCH_L, 0], color=line_color, lw=lw, zorder=z)
    ax.plot([0, PITCH_W], [PITCH_L / 2, PITCH_L / 2], color=line_color, lw=lw, zorder=z)

    ax.add_patch(patches.Circle((PITCH_W / 2, PITCH_L / 2), 9.15, fill=False, edgecolor=line_color, lw=lw, zorder=z))
    ax.scatter([PITCH_W / 2], [PITCH_L / 2], color=line_color, s=16, zorder=z)

    pa_w, pa_l = 40.32, 16.5
    x0 = (PITCH_W - pa_w) / 2
    ax.add_patch(patches.Rectangle((x0, 0), pa_w, pa_l, fill=False, edgecolor=line_color, lw=lw, zorder=z))
    ax.add_patch(patches.Rectangle((x0, PITCH_L - pa_l), pa_w, pa_l, fill=False, edgecolor=line_color, lw=lw, zorder=z))

    gb_w, gb_l = 18.32, 5.5
    gx0 = (PITCH_W - gb_w) / 2
    ax.add_patch(patches.Rectangle((gx0, 0), gb_w, gb_l, fill=False, edgecolor=line_color, lw=lw, zorder=z))
    ax.add_patch(patches.Rectangle((gx0, PITCH_L - gb_l), gb_w, gb_l, fill=False, edgecolor=line_color, lw=lw, zorder=z))

    ax.scatter([PITCH_W / 2, PITCH_W / 2], [11.0, PITCH_L - 11.0], color=line_color, s=14, zorder=z)
    ax.add_patch(patches.Arc((PITCH_W / 2, 11.0), 18.3, 18.3, angle=0, theta1=37, theta2=143, color=line_color, lw=lw, zorder=z))
    ax.add_patch(patches.Arc((PITCH_W / 2, PITCH_L - 11.0), 18.3, 18.3, angle=0, theta1=217, theta2=323, color=line_color, lw=lw, zorder=z))

    ax.add_patch(patches.Arc((0, 0), 3.0, 3.0, theta1=0, theta2=90, color=line_color, lw=lw, zorder=z))
    ax.add_patch(patches.Arc((PITCH_W, 0), 3.0, 3.0, theta1=90, theta2=180, color=line_color, lw=lw, zorder=z))
    ax.add_patch(patches.Arc((0, PITCH_L), 3.0, 3.0, theta1=270, theta2=360, color=line_color, lw=lw, zorder=z))
    ax.add_patch(patches.Arc((PITCH_W, PITCH_L), 3.0, 3.0, theta1=180, theta2=270, color=line_color, lw=lw, zorder=z))

    ax.set_xlim(-2.5, PITCH_W + 2.5)
    ax.set_ylim(-2.5, PITCH_L + 2.5)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_direction_bar(ax):
    ax.text(
        PITCH_W / 2, -5.8, "Direction of play  >>>>>>",
        color="#1A1A1A", fontsize=9, fontweight="bold", style="italic", ha="center", va="center"
    )


def load_data(csv_path):
    players_by_frame = defaultdict(list)
    ball_by_frame = {}
    max_x, max_y = DEFAULT_IMG_W, DEFAULT_IMG_H

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            frame = int(float(row["frame"]))
            cls_name = row["class"].strip().lower()
            track_id = int(float(row["track_id"]))
            x1, y1, x2, y2 = float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])
            cx = float(row["center_x"]) if row.get("center_x") else (x1 + x2) / 2.0
            cy = float(row["center_y"]) if row.get("center_y") else (y1 + y2) / 2.0
            max_x = max(max_x, x2)
            max_y = max(max_y, y2)

            if cls_name in ("sports ball", "ball") or track_id == -1:
                ball_by_frame[frame] = (cx, cy)
            else:
                raw_tid = row.get("team_id", "")
                if raw_tid in ("", None):
                    continue
                team_id = int(float(raw_tid))
                if team_id in (0, 1):
                    players_by_frame[frame].append((team_id, cx, y2))

    return players_by_frame, ball_by_frame, max_x, max_y


def clean_and_interpolate_ball(ball_by_frame):
    frames = sorted(ball_by_frame.keys())
    if not frames:
        return {}, 0

    cleaned = {}
    for i, f in enumerate(frames):
        bx, by = ball_by_frame[f]
        bad = False
        if 0 < i < len(frames) - 1:
            fp, fn = frames[i - 1], frames[i + 1]
            if (f - fp) <= 2 and (fn - f) <= 2:
                px, py = ball_by_frame[fp]
                nx, ny = ball_by_frame[fn]
                if np.hypot(bx - px, by - py) > MAX_BALL_JUMP_PX and np.hypot(bx - nx, by - ny) > MAX_BALL_JUMP_PX:
                    bad = True
        if not bad:
            cleaned[f] = (bx, by)

    interp = dict(cleaned)
    c_frames = sorted(cleaned.keys())
    for a, b in zip(c_frames[:-1], c_frames[1:]):
        gap = b - a
        if 1 < gap <= MAX_BALL_INTERP_GAP + 1:
            x0, y0 = cleaned[a]
            x1, y1 = cleaned[b]
            for f in range(a + 1, b):
                t = (f - a) / gap
                interp[f] = (x0 + t * (x1 - x0), y0 + t * (y1 - y0))

    return interp, len(cleaned)


def compute_possession(players_by_frame, ball_interp):
    raw_owner = {}
    for f, (bx, by) in sorted(ball_interp.items()):
        players = players_by_frame.get(f, [])
        if not players:
            continue
        best_dist = float("inf")
        best_team = None
        for team_id, px, py in players:
            d = np.hypot(px - bx, py - by)
            if d < best_dist:
                best_dist = d
                best_team = team_id
        if best_team is not None and best_dist <= POSSESSION_RADIUS_PX:
            raw_owner[f] = best_team

    smoothed = {}
    for f, owner in raw_owner.items():
        votes = [raw_owner[k] for k in (f - 1, f, f + 1) if k in raw_owner]
        if votes.count(0) > votes.count(1):
            smoothed[f] = 0
        elif votes.count(1) > votes.count(0):
            smoothed[f] = 1
        else:
            smoothed[f] = owner
    return smoothed


def cluster_nodes(points_xy, k=11, min_dist=8.0):
    if len(points_xy) == 0:
        return np.empty((0, 2), dtype=np.float32)

    pts = np.array(points_xy, dtype=np.float32)
    unique_n = len(np.unique(np.round(pts, 1), axis=0))
    actual_k = min(k, unique_n)
    if actual_k <= 0:
        return np.empty((0, 2), dtype=np.float32)
    if actual_k == 1:
        centers = pts.mean(axis=0, keepdims=True)
    else:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 0.2)
        _, _, centers = cv2.kmeans(pts, actual_k, None, criteria, 12, cv2.KMEANS_PP_CENTERS)

    order = np.lexsort((centers[:, 0], centers[:, 1]))
    centers = centers[order].copy()

    for _ in range(90):
        moved = False
        for i in range(len(centers)):
            for j in range(i + 1, len(centers)):
                diff = centers[j] - centers[i]
                dist = float(np.hypot(diff[0], diff[1]))
                if dist < min_dist:
                    direction = np.array([1.0, 0.0], dtype=np.float32) if dist < 1e-4 else diff / dist
                    push = (min_dist - dist) * 0.52
                    centers[i] -= direction * push
                    centers[j] += direction * push
                    moved = True
        centers[:, 0] = np.clip(centers[:, 0], 5.5, PITCH_W - 5.5)
        centers[:, 1] = np.clip(centers[:, 1], 5.5, PITCH_L - 5.5)
        if not moved:
            break

    return centers


def make_heatmap_grid(points_xy, bins_x=68, bins_y=105):
    grid = np.zeros((bins_y, bins_x), dtype=np.float32)
    for px, py in points_xy:
        ix = int(np.clip(px, 0, bins_x - 1))
        iy = int(np.clip(py, 0, bins_y - 1))
        grid[iy, ix] += 1.0
    smooth = cv2.GaussianBlur(grid, (25, 25), sigmaX=5.2, sigmaY=5.2)
    if smooth.max() > 0:
        smooth /= smooth.max()
    return smooth


def plot_heatmaps(team_pts, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 8.2), facecolor="#F4F5F7")
    for idx, team_id in enumerate((0, 1)):
        ax = axes[idx]
        draw_vertical_pitch(ax, striped=True, bg_color="#3E8040", stripe_color="#4B924D", line_color="#FFFFFF")
        pts = team_pts[team_id]
        if pts:
            hm = make_heatmap_grid(pts)
            hm_masked = np.ma.masked_less(hm, 0.08)
            ax.imshow(
                hm_masked, origin="lower", extent=[0, PITCH_W, 0, PITCH_L],
                cmap=HEATMAP_CMAP, alpha=0.82, vmin=0.08, vmax=0.95, zorder=2
            )
        ax.set_title(
            f"{TEAM_STYLE[team_id]['label']} ({len(pts)} samples)",
            color="#111111", fontsize=11.5, fontweight="bold", pad=10
        )
        ax.set_ylim(-8.5, PITCH_L + 2.5)
        draw_direction_bar(ax)

    fig.suptitle("Team Spatial Heatmaps (Vertical Broadcast View)", color="#111111", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_average_positions(team_pts, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 8.2), facecolor="#F0F2F5")
    node_counts = {}
    for idx, team_id in enumerate((0, 1)):
        ax = axes[idx]
        draw_vertical_pitch(ax, striped=False, bg_color="#3E7C59", line_color="#FFFFFF")
        style = TEAM_STYLE[team_id]
        centers = cluster_nodes(team_pts[team_id], k=11, min_dist=8.2)
        node_counts[team_id] = len(centers)

        ax.annotate(
            "",
            xy=(PITCH_W / 2, PITCH_L * 0.70),
            xytext=(PITCH_W / 2, PITCH_L * 0.30),
            arrowprops=dict(
                arrowstyle="simple,head_width=1.8,head_length=1.6,tail_width=0.65",
                color="#FFFFFF", alpha=0.42, linewidth=0
            ),
            zorder=2,
        )

        start_num = 1 if team_id == 0 else 12
        for k, (cx, cy) in enumerate(centers):
            face = style["gk"] if k == 0 else style["fill"]
            ax.add_patch(patches.Circle((cx, cy), radius=4.1, facecolor=face, edgecolor="none", zorder=5))
            ax.text(
                cx, cy, str(start_num + k), color=style["text"],
                fontsize=10.5, fontweight="bold", ha="center", va="center", zorder=6
            )

        ax.set_title(
            f"{style['label']} ({start_num}-{start_num + len(centers) - 1})",
            color="#111111", fontsize=11.5, fontweight="bold", pad=10
        )

    fig.suptitle("Average Team Positions (Attack Direction ↑)", color="#111111", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    return node_counts


def plot_with_vs_without_ball(state_pts, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 13.0), facecolor="#F0F2F5")
    states = [("with", "With Ball"), ("without", "Without Ball")]
    for r, team_id in enumerate((0, 1)):
        style = TEAM_STYLE[team_id]
        start_num = 1 if team_id == 0 else 12
        for c, (key, title_suffix) in enumerate(states):
            ax = axes[r, c]
            draw_vertical_pitch(ax, striped=False, bg_color="#3E7C59", line_color="#FFFFFF")
            pts = state_pts[(team_id, key)]
            centers = cluster_nodes(pts, k=11, min_dist=8.2)

            ax.annotate(
                "",
                xy=(PITCH_W / 2, PITCH_L * 0.70),
                xytext=(PITCH_W / 2, PITCH_L * 0.30),
                arrowprops=dict(
                    arrowstyle="simple,head_width=1.4,head_length=1.3,tail_width=0.5",
                    color="#FFFFFF", alpha=0.38, linewidth=0
                ),
                zorder=2,
            )

            for k, (cx, cy) in enumerate(centers):
                face = style["gk"] if k == 0 else style["fill"]
                ax.add_patch(patches.Circle((cx, cy), radius=4.0, facecolor=face, edgecolor="none", zorder=5))
                ax.text(
                    cx, cy, str(start_num + k), color=style["text"],
                    fontsize=9.5, fontweight="bold", ha="center", va="center", zorder=6
                )

            ax.set_title(
                f"{style['short']} - {title_suffix} ({len(pts)} samples)",
                color="#111111", fontsize=11, fontweight="bold", pad=8
            )

    fig.suptitle("Team Shape: With Ball vs Without Ball", color="#111111", fontsize=14, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_possession_and_momentum(possession_by_frame, max_frame, out_path):
    total_pos = len(possession_by_frame)
    t0_cnt = sum(1 for v in possession_by_frame.values() if v == 0)
    t1_cnt = sum(1 for v in possession_by_frame.values() if v == 1)
    t0_pct = (t0_cnt / total_pos * 100.0) if total_pos else 0.0
    t1_pct = (t1_cnt / total_pos * 100.0) if total_pos else 0.0

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(12.5, 6.5), facecolor="#111111",
        gridspec_kw={"height_ratios": [1.0, 2.3]}
    )

    ax_top.set_facecolor("#111111")
    if total_pos > 0:
        ax_top.barh([0], [t0_pct], color=TEAM_STYLE[0]["bar"], edgecolor="#CCCCCC", height=0.55)
        ax_top.barh([0], [t1_pct], left=[t0_pct], color=TEAM_STYLE[1]["bar"], edgecolor="#CCCCCC", height=0.55)
        if t0_pct >= 10:
            ax_top.text(t0_pct / 2, 0, f"{TEAM_STYLE[0]['short']} {t0_pct:.1f}%", color="#111111", fontsize=12, fontweight="bold", ha="center", va="center")
        if t1_pct >= 10:
            ax_top.text(t0_pct + t1_pct / 2, 0, f"{TEAM_STYLE[1]['short']} {t1_pct:.1f}%", color="#FFFFFF", fontsize=12, fontweight="bold", ha="center", va="center")
    else:
        ax_top.text(50, 0, "No possession frames detected", color="#FFFFFF", ha="center", va="center")

    ax_top.set_xlim(0, 100)
    ax_top.set_ylim(-0.6, 0.6)
    ax_top.set_yticks([])
    ax_top.set_xticks([0, 25, 50, 75, 100])
    ax_top.tick_params(colors="#CCCCCC")
    ax_top.set_title(f"Estimated Possession ({total_pos} ball-controlled frames)", color="#FFFFFF", fontsize=13, fontweight="bold", pad=10)
    for spine in ("top", "right", "left"):
        ax_top.spines[spine].set_visible(False)
    ax_top.spines["bottom"].set_color("#555555")

    ax_bot.set_facecolor("#1A1A1A")
    bucket_frames = max(1, int(round(BUCKET_SECONDS * FPS)))
    num_buckets = (max_frame // bucket_frames) + 1
    xs, ys, colors, momentum_rows = [], [], [], []

    for b in range(num_buckets):
        f_start, f_end = b * bucket_frames, (b + 1) * bucket_frames
        owners = [v for f, v in possession_by_frame.items() if f_start <= f < f_end]
        if len(owners) < MIN_BUCKET_FRAMES:
            momentum_rows.append({"minute": b, "frames": len(owners), "t0_balance": None})
            continue
        balance = ((owners.count(0) - owners.count(1)) / len(owners)) * 100.0
        xs.append(b)
        ys.append(balance)
        colors.append(TEAM_STYLE[0]["bar"] if balance >= 0 else TEAM_STYLE[1]["bar"])
        momentum_rows.append({"minute": b, "frames": len(owners), "t0_balance": round(balance, 1)})

    ax_bot.axhline(0, color="#FFFFFF", lw=1.0, alpha=0.8)
    if xs:
        ax_bot.bar(xs, ys, width=0.72, color=colors, edgecolor="#222222", alpha=0.92, zorder=3)

    ax_bot.set_ylim(-105, 105)
    ax_bot.set_xlim(-0.7, max(1, num_buckets - 0.3))
    ax_bot.set_xticks(range(num_buckets))
    ax_bot.set_xticklabels([f"{m}m" for m in range(num_buckets)], color="#DDDDDD")
    ax_bot.set_yticks([-100, -50, 0, 50, 100])
    ax_bot.set_yticklabels(
        [f"{TEAM_STYLE[1]['short']} 100%", f"{TEAM_STYLE[1]['short']} 50%", "Even", f"{TEAM_STYLE[0]['short']} 50%", f"{TEAM_STYLE[0]['short']} 100%"],
        color="#DDDDDD"
    )
    ax_bot.grid(axis="y", color="#444444", ls="--", lw=0.6, alpha=0.6, zorder=0)
    ax_bot.set_xlabel("Clip Timeline (minutes)", color="#DDDDDD", fontsize=10.5)
    ax_bot.set_title("Possession Momentum Timeline (1-minute bins)", color="#FFFFFF", fontsize=13, fontweight="bold", pad=10)
    for spine in ("top", "right"):
        ax_bot.spines[spine].set_visible(False)
    ax_bot.spines["left"].set_color("#555555")
    ax_bot.spines["bottom"].set_color("#555555")

    plt.tight_layout(pad=2.0)
    plt.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)

    return {
        "total_possession_frames": total_pos,
        "team_0_frames": t0_cnt,
        "team_1_frames": t1_cnt,
        "team_0_pct": round(t0_pct, 2),
        "team_1_pct": round(t1_pct, 2),
        "momentum_bins": momentum_rows,
    }


def analyze_match(match_dir):
    csv_path = match_dir / "tracking_with_teams.csv"
    if not csv_path.exists():
        return

    match_name = match_dir.name
    out_dir = OUTPUT_DIR / match_name
    out_dir.mkdir(parents=True, exist_ok=True)

    players_by_frame, ball_raw, img_w, img_h = load_data(csv_path)
    ball_interp, cleaned_ball_frames = clean_and_interpolate_ball(ball_raw)
    possession = compute_possession(players_by_frame, ball_interp)

    all_frames = sorted(set(players_by_frame.keys()) | set(ball_raw.keys()))
    max_frame = max(all_frames) if all_frames else 0

    team_pts = {0: [], 1: []}
    state_pts = {(0, "with"): [], (0, "without"): [], (1, "with"): [], (1, "without"): []}

    for f, plist in players_by_frame.items():
        owner = possession.get(f)
        for team_id, px, py in plist:
            sx, sy = to_vertical_pitch(px, py, img_w, img_h, flip_attack=FLIP_ATTACK.get(team_id, False))
            team_pts[team_id].append((sx, sy))
            if owner is not None:
                key = "with" if owner == team_id else "without"
                state_pts[(team_id, key)].append((sx, sy))

    plot_heatmaps(team_pts, out_dir / "1_team_heatmaps.png")
    node_counts = plot_average_positions(team_pts, out_dir / "2_average_positions.png")
    plot_with_vs_without_ball(state_pts, out_dir / "3_shape_with_vs_without_ball.png")
    pos_summary = plot_possession_and_momentum(possession, max_frame, out_dir / "4_possession_and_momentum.png")

    metrics = {
        "match": match_name,
        "frames_with_players": len(players_by_frame),
        "ball_frames_raw": len(ball_raw),
        "ball_frames_after_outlier_filter": cleaned_ball_frames,
        "ball_frames_after_short_interpolation": len(ball_interp),
        "team_samples": {"team_0": len(team_pts[0]), "team_1": len(team_pts[1])},
        "avg_position_nodes": {"team_0": node_counts[0], "team_1": node_counts[1]},
        "possession": pos_summary,
    }

    with open(out_dir / "summary_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n[DONE] {match_name}")
    print(f"Frames: {len(players_by_frame)} | Ball (raw -> interp): {len(ball_raw)} -> {len(ball_interp)}")
    print(f"Possession: {TEAM_STYLE[0]['short']} {pos_summary['team_0_pct']:.1f}% | {TEAM_STYLE[1]['short']} {pos_summary['team_1_pct']:.1f}%")
    print(f"Saved to: {out_dir}")


if __name__ == "__main__":
    if not INTEGRATED_DIR.exists():
        print(f"Folder not found: {INTEGRATED_DIR}")
    else:
        for d in sorted(INTEGRATED_DIR.iterdir()):
            if d.is_dir():
                analyze_match(d)