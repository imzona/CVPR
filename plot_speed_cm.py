
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
plot_ankle_dy_cm.py
-------------------
Plot the `ankle_dy_cm` column (created by preprocess_scale_ankle_motion.py).

Usage:
  python plot_speed_cm.py --input U11113024_scaled.csv --out speed_cm_plot.png
"""
import argparse, pandas as pd
import matplotlib.pyplot as plt
import os

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="CSV with ankle_speed_abs_cm_s")
    ap.add_argument("--out", default=None, help="Output PNG path")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    if "ankle_dy_cm" not in df.columns:
        raise SystemExit("檔案中沒有 'ankle_dy_cm' 欄位，請先執行前處理腳本產生該欄位。")

    plt.figure()
    plt.plot(df["ankle_speed_abs_cm_s"])
    plt.title(f"RIGHT_ANKLE ΔY (cm) per frame\n{os.path.basename(args.input)}")
    plt.xlabel("Frame index (t)")
    plt.ylabel("ΔY (cm)")
    plt.tight_layout()

    out = args.out or os.path.splitext(args.input)[0] + "_ankle_dy_cm.png"
    plt.savefig(out, dpi=150)
    print("Saved:", out)

if __name__ == "__main__":
    main()
