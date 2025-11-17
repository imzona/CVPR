#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
preprocess_scale_ankle_motion.py  (with knee angle & angular velocity)
----------------------------------------------------------------------
(1) Linear measures: The ankle’s Y-axis displacement is converted to centimeters using the real-time shoulder–hip scale factor, and both linear velocity and absolute velocity of the ankle (cm/s) are computed.

(2) Angular measures: The HIP–KNEE and ANKLE–KNEE vectors are used to compute the knee joint angle and its angular velocity (deg/s).
※ Angle and angular-velocity measurements are scale-invariant and therefore do not require centimeter conversion.

Usage:
  python preprocess_scale_ankle_motion.py \
    --input /path/StudentA.csv \
    --out   /path/StudentA_scaled.csv \
    --actual_len_cm 54 \
    --fps 60

Required columns (uppercase, MediaPipe Pose style):
  RIGHT_SHOULDER_X, RIGHT_SHOULDER_Y,
  RIGHT_HIP_X,      RIGHT_HIP_Y,
  RIGHT_ANKLE_Y,
  RIGHT_KNEE_X,     RIGHT_KNEE_Y,
  RIGHT_ANKLE_X,    RIGHT_ANKLE_Y
"""

import argparse
import numpy as np
import pandas as pd
import math

COLS = dict(
    RSX="RIGHT_SHOULDER_X", RSY="RIGHT_SHOULDER_Y",
    RHX="RIGHT_HIP_X",      RHY="RIGHT_HIP_Y",
    RKX="RIGHT_KNEE_X",     RKY="RIGHT_KNEE_Y",
    RAX="RIGHT_ANKLE_X",    RAY="RIGHT_ANKLE_Y",
)

def angle_at_knee_deg(hip_x, hip_y, knee_x, knee_y, ankle_x, ankle_y):
    """
    Knee-angle computation (knee as the vertex):
    Define vectors v1 = HIP − KNEE and v2 = ANKLE − KNEE.
    The angle is computed using atan2( cross2d(v1, v2), dot(v1, v2) ), which produces a value in the range (−180°, 180°].
    This value is then converted to the corresponding interior angle in the range [0°, 180°].
    The final returned angle is expressed in degrees.
    """
    v1x = hip_x - knee_x
    v1y = hip_y - knee_y
    v2x = ankle_x - knee_x
    v2y = ankle_y - knee_y

    dot = v1x * v2x + v1y * v2y
    cross = v1x * v2y - v1y * v2x  # z-component of the 2D cross
    ang = math.degrees(math.atan2(cross, dot))  # (-180,180]

    # Convert to a 0–180° interior angle: take |ang| and fold values >180° back into range
    ang = abs(ang)
    if ang > 180.0:
        ang = 360.0 - ang
    if ang > 180.0:
        ang = 180.0
    return ang

def unwrap_deg(series_deg):
    """
    Apply phase unwrapping on the angle sequence to avoid ±180° discontinuities that cause large frame-to-frame differences.
    Procedure: convert to radians → np.unwrap → convert back to degrees
    """
    rad = np.radians(series_deg)
    rad_unw = np.unwrap(rad)
    return np.degrees(rad_unw)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Input CSV path")
    ap.add_argument("--out", required=True, help="Output CSV path")
    ap.add_argument("--actual_len_cm", type=float, required=True,
                    help="Actual RIGHT_SHOULDER–RIGHT_HIP distance in cm")
    ap.add_argument("--fps", type=int, default=60, help="Frames per second (default 60)")
    args = ap.parse_args()

    df = pd.read_csv(args.input)

    # check
    required = [
        COLS["RSX"], COLS["RSY"],
        COLS["RHX"], COLS["RHY"],
        COLS["RAY"],                 
        COLS["RKX"], COLS["RKY"],    
        COLS["RAX"], COLS["RAY"],    
    ]
    for k in required:
        if k not in df.columns:
            raise ValueError(f"Missing required column: {k}")

    # ===== 1) Linear scale: shoulder–hip pixel distance → per-frame scale factor (cm/px) =====
    dx = df[COLS["RSX"]].to_numpy(float) - df[COLS["RHX"]].to_numpy(float)
    dy = df[COLS["RSY"]].to_numpy(float) - df[COLS["RHY"]].to_numpy(float)
    d_px = np.sqrt(dx*dx + dy*dy)
    eps = 1e-6
    s_cm_per_px = args.actual_len_cm / np.clip(d_px, eps, None)

    # ===== 2) Ankle Y-axis displacement/velocity (cm) =====
    ray = df[COLS["RAY"]].to_numpy(float)
    delta_y_px = np.full_like(ray, np.nan)
    if len(ray) >= 2:
        delta_y_px[:-1] = ray[1:] - ray[:-1]
    delta_y_cm = delta_y_px * s_cm_per_px
    ankle_vel_cm_s = delta_y_cm * float(args.fps)
    ankle_speed_abs_cm_s = np.abs(delta_y_cm)  
    ankle_y_cumsum_cm = np.nancumsum(np.where(np.isfinite(delta_y_cm), delta_y_cm, 0.0))

    # ===== 3) Knee joint angle and angular velocity (degrees, deg/s) =====
    hip_x = df[COLS["RHX"]].to_numpy(float)
    hip_y = df[COLS["RHY"]].to_numpy(float)
    knee_x = df[COLS["RKX"]].to_numpy(float)
    knee_y = df[COLS["RKY"]].to_numpy(float)
    ank_x = df[COLS["RAX"]].to_numpy(float)
    ank_y = df[COLS["RAY"]].to_numpy(float)

    knee_angle_deg = np.array([
        angle_at_knee_deg(hip_x[i], hip_y[i], knee_x[i], knee_y[i], ank_x[i], ank_y[i])
        if np.isfinite(hip_x[i]) and np.isfinite(hip_y[i]) and
           np.isfinite(knee_x[i]) and np.isfinite(knee_y[i]) and
           np.isfinite(ank_x[i]) and np.isfinite(ank_y[i])
        else np.nan
        for i in range(len(df))
    ], dtype=float)

    # Phase unwrapping to avoid ±180° discontinuities that cause large frame-to-frame differences
    knee_angle_unw_deg = unwrap_deg(knee_angle_deg)

    knee_angvel_deg_s = np.full_like(knee_angle_unw_deg, np.nan)
    if len(knee_angle_unw_deg) >= 2:
        dtheta = knee_angle_unw_deg[1:] - knee_angle_unw_deg[:-1]       # deg/frame
        knee_angvel_deg_s[:-1] = dtheta * float(args.fps)               # deg/s
    knee_angspeed_abs_deg_s = np.abs(knee_angvel_deg_s)

    # ===== 4) Output =====
    out = df.copy()
    out["RS_RH_dist_px"] = d_px
    out["scale_cm_per_px"] = s_cm_per_px

    out["ankle_dy_px"] = delta_y_px
    out["ankle_dy_cm"] = delta_y_cm
    out["ankle_vel_cm_s"] = ankle_vel_cm_s
    out["ankle_speed_abs_cm_s"] = ankle_speed_abs_cm_s
    out["ankle_y_cumsum_cm"] = ankle_y_cumsum_cm

    out["knee_angle_deg"] = knee_angle_deg
    out["knee_angle_unwrapped_deg"] = knee_angle_unw_deg
    out["knee_angvel_deg_s"] = knee_angvel_deg_s
    out["knee_angspeed_abs_deg_s"] = knee_angspeed_abs_deg_s

    out.to_csv(args.out, index=False, encoding="utf-8-sig")
    print("finished")

if __name__ == "__main__":
    main()
