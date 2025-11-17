#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
plot_compare_llm_imputation.py
------------------------------
Plot comparison of LLM-based interpolation results:
  baseline.csv、nlp_llm_imputed.csv、mm_llm_imputed.csv
  must all contain the same numeric field (e.g., ankle_speed_abs_cm_s or knee_angspeed_abs_deg_s).

Output：
  - compare_boxplot.png
  - compare_violin.png
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ================== “User settings ==================
BASELINE_CSV = r"./StudentA_scaled.csv"
NLP_IMPUTED_CSV = r"./out_speed/StudentA_scaled_nlp_llm_median_imputed.csv"
MM_IMPUTED_CSV  = r"./out_speed/StudentA_scaled_mm_llm_median_imputed.csv"

TARGET_COL = "ankle_speed_abs_cm_s"   # Name of the field to compare
OUT_DIR = "./out_speed"
# ===============================================

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    df_base = pd.read_csv(BASELINE_CSV)
    df_nlp  = pd.read_csv(NLP_IMPUTED_CSV)
    df_mm   = pd.read_csv(MM_IMPUTED_CSV)

    for df, name in zip([df_base, df_nlp, df_mm],
                        ["baseline", "nlp_llm", "mm_llm"]):
        if TARGET_COL not in df.columns:
            raise ValueError(f"{name} Missing field {TARGET_COL}")

    # Construct comparison dataframe
    data = pd.DataFrame({
        "Original": df_base[TARGET_COL],
        "nlp_llm": df_nlp[TARGET_COL],
        "mm_llm": df_mm[TARGET_COL],
    })

    melted = data.melt(var_name="Source", value_name=TARGET_COL)

    # ============ Boxplot ============
    plt.figure(figsize=(8,6))
    sns.boxplot(x="Source", y=TARGET_COL, data=melted, palette="Set2", width=0.5)
    # sns.stripplot(x="Source", y=TARGET_COL, data=melted, color="gray", size=2, alpha=0.4)
    plt.title(f"Student A Distribution Comparison (Boxplot)")
    plt.ylabel("Speed(cm/s)")
    plt.xlabel("")
    plt.grid(True, axis='y', linestyle='--', alpha=0.5)
    box_path = os.path.join(OUT_DIR, "studentA_compare_boxplot.png")
    plt.tight_layout()
    plt.savefig(box_path, dpi=300)
    plt.close()
    print("Saved:", box_path)

    # ============ Violin Plot ============
    plt.figure(figsize=(8,6))
    sns.violinplot(x="Source", y=TARGET_COL, data=melted, palette="Pastel2", cut=0, inner="box")
    plt.title(f"Student A Distribution Comparison (Violin Plot)")
    plt.ylabel("Speed(cm/s)")
    plt.xlabel("")
    plt.grid(True, axis='y', linestyle='--', alpha=0.5)
    violin_path = os.path.join(OUT_DIR, "studentA_compare_violin.png")
    plt.tight_layout()
    plt.savefig(violin_path, dpi=300)
    plt.close()
    print("Saved:", violin_path)

if __name__ == "__main__":
    main()
