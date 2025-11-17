#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
apply_global_median_impute_from_llm.py
--------------------------------------
讀取：
  1) 原始 / scaled CSV
  2) LLM 輸出的 JSON（裡面有 anomalies[]）

針對 JSON 中 is_anomaly=true 的幀，用「全檔案的 median（排除這些幀）」做補值。

輸出：
  - *_nlp_llm_median_imputed.csv
"""

import os
import json
import numpy as np
import pandas as pd

# ======== 這裡改成你的檔名即可 ========
CSV_PATH   = "./U11113024_scaled.csv"
JSON_PATH  = "./out_speed/U11113024_scaled_mm_llm.json"
COL_NAME   = "ankle_speed_abs_cm_s"
OUT_DIR    = "./out_speed"
# ====================================

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1) 讀 CSV
    df = pd.read_csv(CSV_PATH)
    if COL_NAME not in df.columns:
        raise SystemExit(f"找不到欄位 {COL_NAME} ，實際欄位有：{list(df.columns)}")

    n = len(df)

    # 2) 讀 LLM JSON，取出 is_anomaly=true 的幀
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        result = json.load(f)

    anomalies = result.get("anomalies", [])
    # 用 frames_checked 補值（所有 μ+σ 候選都補）
    frames_to_impute = sorted(set(result.get("frames_checked", [])))


    # 防呆：確保在 0~n-1 範圍內
    frames_to_impute = [f for f in frames_to_impute if 0 <= f < n]

    print(f"[info] 準備補值的幀數：{len(frames_to_impute)} -> {frames_to_impute}")

    # 3) 計算「全檔案 median（排除這些異常幀）」作為 baseline
    col_vals = pd.to_numeric(df[COL_NAME], errors="coerce").to_numpy(dtype=float)

    mask_keep = np.ones(n, dtype=bool)
    mask_keep[frames_to_impute] = False

    if mask_keep.any():
        median_val = float(np.nanmedian(col_vals[mask_keep]))
    else:
        # 若不小心全部都被視為異常，就退回用全欄位 median
        median_val = float(np.nanmedian(col_vals))

    print(f"[info] 全檔 median (排除異常幀) = {median_val:.4f}")

    # 4) 套用補值
    df_imputed = df.copy()
    for fidx in frames_to_impute:
        df_imputed.loc[fidx, COL_NAME] = median_val

    # 5) 存檔
    stem = os.path.splitext(os.path.basename(CSV_PATH))[0]
    out_csv = os.path.join(OUT_DIR, f"{stem}_mm_llm_median_imputed.csv")
    df_imputed.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print("Saved imputed CSV:", out_csv)

if __name__ == "__main__":
    main()
