#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

INPUT_PATH = r"./U11113023_scaled.csv"
TARGET_COL = "ankle_speed_abs_cm_s"
OUT_DIR    = r"./out_speed"

# ===== Frames range =====
START_FRAME = 50
END_FRAME   = 100
# =====================================

GT_FRAMES_1BASE = [
    70, 71, 75, 96, 97, 98, 100, 101, 102, 103,
    128, 129, 130, 131, 132, 133, 161, 162,
    255, 256, 257, 258, 260, 306, 311, 312, 313,
    363, 364, 366,
    384, 385, 386, 387, 388, 389, 390, 391,
    410, 412, 413, 416, 417, 418, 419,
    444, 445,
    467, 468, 469, 470,
    499, 500, 501, 502,
    523, 524, 525,
    551, 552, 553, 555,
    585, 586, 606
]

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    df = pd.read_csv(INPUT_PATH)
    stem = Path(INPUT_PATH).stem

    if TARGET_COL not in df.columns:
        raise SystemExit(f"Not found {TARGET_COL}，Current fields:{list(df.columns)[:10]}")

    y_full = df[TARGET_COL].astype(float).to_numpy()
    n = len(y_full)

    # frame number（1-based）
    if "frame" in df.columns:
        frames = df["frame"].astype(int).to_numpy()
    else:
        frames = np.arange(1, n + 1)

    mask_range = (frames >= START_FRAME) & (frames <= END_FRAME)
    frames_plot = frames[mask_range]
    y = y_full[mask_range]

    gt_in_range = [f for f in GT_FRAMES_1BASE if START_FRAME <= f <= END_FRAME]

    idx_gt = []
    frame_to_local_idx = {int(f): i for i, f in enumerate(frames_plot)}
    for f in gt_in_range:
        if f in frame_to_local_idx:
            idx_gt.append(frame_to_local_idx[f])
    idx_gt = sorted(set(idx_gt))

    # IQR
    q1 = np.nanpercentile(y, 25)
    q3 = np.nanpercentile(y, 75)
    iqr = q3 - q1
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr

    plt.figure(figsize=(10, 4))
    plt.plot(frames_plot, y, color="#1f77b4", linewidth=1.0, label="original")

    if idx_gt:
        plt.scatter(
            frames_plot[idx_gt],
            y[idx_gt],
            facecolors="none",
            edgecolors="red",
            s=35,
            linewidths=1.0,
            label="Anomalies",
        )

    # plt.axhline(high, color="gray", linestyle="--", linewidth=1.0,
                # label="IQR bounds (±1.5×IQR)")
    # plt.axhline(low, color="gray", linestyle="--", linewidth=1.0)

    plt.xlabel("frame")
    plt.ylabel("Speed(cm/s)")
    plt.title("Time series Outliers")
    plt.grid(axis="y", linestyle="--", alpha=0.3)
    plt.legend(loc="upper right")
    plt.tight_layout()

    out_fig = os.path.join(OUT_DIR, f"{stem}_timeseries.png")
    plt.savefig(out_fig, dpi=300)
    plt.close()
    print("Saved figure:", out_fig)

if __name__ == "__main__":
    main()
