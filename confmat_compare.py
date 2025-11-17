#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
confmat_compare.py
--------------------------------
Generate confusion matrices for Taekwondo anomaly detection: 
GT vs. NLP_LLM and GT vs. MM, and compute Precision, Recall, and F1-Score.

"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, 
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score
)

N_FRAMES = 606  # total frame

GT_FRAMES = [
    16, 39, 40, 41, 42, 65, 66, 93, 94, 255, 451, 452, 453
]  # 65

NLP_FRAMES = [
    14, 15, 18, 20, 37, 41, 42, 43, 45, 47, 63,  65, 73, 75, 
    87,  91, 93, 99, 103, 119, 125, 127, 129, 145, 151, 153, 
    155, 165, 167, 171, 173, 176, 180,  182, 192, 200, 204, 
    206, 208, 224, 226, 228, 232,  234, 254, 260, 262, 276, 280, 286, 288, 308, 316, 318, 329, 335, 341, 343, 363, 365, 371, 373, 393, 399, 401, 421, 429, 431, 443, 449, 451, 453, 459, 482, 490, 510, 514, 516, 520, 538, 540, 542, 546, 550, 580, 600, 602, 608, 610, 612
]  # 59
# =====================================================
MM_FRAMES = [
    14, 15, 66, 93, 151, 254, 600
]

def to_bool_array(n_frames, anomaly_list):
    """Convert anomaly frame indices into a 0/1 array."""
    y = np.zeros(n_frames, dtype=int)
    for f in anomaly_list:
        idx = f - 1 
        if 0 <= idx < n_frames:
            y[idx] = 1
    return y


# (Anomaly=1, Normal=0)
y_true = to_bool_array(N_FRAMES, GT_FRAMES)

# --- 1. GT vs NLP_LLM ---

print("=" * 30)
print("     GT vs NLP_LLM")
print("=" * 30)

y_pred_nlp = to_bool_array(N_FRAMES, NLP_FRAMES)
cm_nlp = confusion_matrix(y_true, y_pred_nlp, labels=[1, 0])

# plot
disp_nlp = ConfusionMatrixDisplay(
    confusion_matrix=cm_nlp,
    display_labels=["Anomaly", "Normal"]
)
plt.figure(figsize=(5, 5))
disp_nlp.plot(values_format='d', cmap="Blues")
plt.title("Student B\nGT vs NLP_LLM Confusion Matrix\n(Positive = Anomaly)")
plt.tight_layout()
plt.savefig("B_confusion_gt_vs_nlp.png", dpi=300)
plt.close() 

print("=== Confusion Matrix (GT vs NLP_LLM) ===")
print(cm_nlp)
TP, FN, FP, TN = cm_nlp[0,0], cm_nlp[0,1], cm_nlp[1,0], cm_nlp[1,1]
print(f"TP={TP}, FN={FN}, FP={FP}, TN={TN}")

# Precision, Recall, F1-Score
# pos_label=1 'Anomaly' (1) is true
# zero_division=0.0 
precision_nlp = precision_score(y_true, y_pred_nlp, pos_label=1, zero_division=0.0)
recall_nlp = recall_score(y_true, y_pred_nlp, pos_label=1, zero_division=0.0)
f1_nlp = f1_score(y_true, y_pred_nlp, pos_label=1, zero_division=0.0)

print("\n--- Metrics (Positive = Anomaly) ---")
print(f"Precision: {precision_nlp:.4f}")
print(f"Recall:    {recall_nlp:.4f}")
print(f"F1-Score:         {f1_nlp:.4f}")


# --- 2. GT vs MM ---

print("\n" + "=" * 30)
print("     GT vs MM")
print("=" * 30)

y_pred_mm = to_bool_array(N_FRAMES, MM_FRAMES)
cm_mm = confusion_matrix(y_true, y_pred_mm, labels=[1, 0])

# plot
disp_mm = ConfusionMatrixDisplay(
    confusion_matrix=cm_mm,
    display_labels=["Anomaly", "Normal"]
)
plt.figure(figsize=(5, 5))
disp_mm.plot(values_format='d', cmap="Blues")
plt.title("Student B\nGT vs MM Confusion Matrix\n(Positive = Anomaly)")
plt.tight_layout()
plt.savefig("B_confusion_gt_vs_mm.png", dpi=300)
plt.close()

print("=== Confusion Matrix (GT vs MM) ===")
print(cm_mm)
TP, FN, FP, TN = cm_mm[0,0], cm_mm[0,1], cm_mm[1,0], cm_mm[1,1]
print(f"TP={TP}, FN={FN}, FP={FP}, TN={TN}")

# Precision, Recall, F1-Score
precision_mm = precision_score(y_true, y_pred_mm, pos_label=1, zero_division=0.0)
recall_mm = recall_score(y_true, y_pred_mm, pos_label=1, zero_division=0.0)
f1_mm = f1_score(y_true, y_pred_mm, pos_label=1, zero_division=0.0)

print("\n--- Metrics (Positive = Anomaly) ---")
print(f"Precision: {precision_mm:.4f}")
print(f"Recall:    {recall_mm:.4f}")
print(f"F1-Score:         {f1_mm:.4f}")

print("\ncompleted:'confusion_gt_vs_nlp.png' 和 'confusion_gt_vs_mm.png'。")