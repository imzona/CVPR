#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
detect_speed_anomalies_nlp_llm_impute.py
---------------------------------------
NLP-only RAG (text-based). LLM performs anomaly detection + imputation,
and this script applies the imputed values directly back to the CSV.

Output:
  - out_speed/<stem>_nlp_llm.json        (LLM full JSON result)
  - out_speed/<stem>_nlp_llm.raw.txt     (raw reply)
  - out_speed/<stem>_imputed.csv         (CSV with applied imputation)
"""

import os, json, pandas as pd, numpy as np, requests

# ========== CONFIG ==========
MODEL = "openai/gpt-4.1-mini"
INPUT_PATH = "./StudentA_scaled.csv"
OUT_DIR = "./out_speed"
RAG_TXT = "./biomechanics_rag_rules.txt"
FPS = 60
OPENROUTER_API = "https://openrouter.ai/api/v1/chat/completions"
API_KEY = os.getenv("OPENROUTER_API_KEY", "sk-or-v1-xxx")  # replace if needed
TIMEOUT = 120
# ============================

def _read_txt(p):
    try:
        with open(p,"r",encoding="utf-8") as f: return f.read()
    except: return "(RULES MISSING)"

def _call_openrouter(messages, model=MODEL):
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
        "X-Title": "NLP LLM Imputation"
    }
    payload = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": 3000,
        "messages": messages,
        "response_format": {"type":"json_object"}
    }
    r = requests.post(OPENROUTER_API, headers=headers, json=payload, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(INPUT_PATH)
    col = "ankle_speed_abs_cm_s" if "ankle_speed_abs_cm_s" in df.columns else df.columns[0]
    y = df[col].astype(float).to_numpy()
    mu, sd = np.nanmean(y), np.nanstd(y)
    thr = mu + sd
    cand_idx = np.where(y > thr)[0].tolist()

    bundle = {
        "file": os.path.basename(INPUT_PATH),
        "fps": FPS,
        "column": col,
        "frames_checked": cand_idx,
        "values": [float(v) for v in y]
    }

    rules = _read_txt(RAG_TXT)
    sys_text = (
        "You are a Taekwondo biomechanics QA assistant.\n"
        "Use ONLY the provided rulebook text for reasoning.\n"
        "Perform anomaly detection and temporal-smoothing imputation.\n"
        "For frames requiring imputation, compute new_value numerically (median or interpolation).\n"
        "Return STRICT JSON with: file,fps,column,frames_checked,anomalies[] each having:\n"
        "frame, rules_triggered[], is_anomaly, explanation, imputation{imputed,method,reason,new_value}"
    )
    messages = [
        {"role":"system","content":[{"type":"text","text":sys_text}]},
        {"role":"user","content":[
            {"type":"text","text":"Rulebook (RAG):\n"+rules},
            {"type":"text","text":"Candidate numeric bundle:\n"+json.dumps(bundle,ensure_ascii=False,indent=2)}
        ]}
    ]

    stem = os.path.splitext(os.path.basename(INPUT_PATH))[0]
    out_json = os.path.join(OUT_DIR, f"{stem}_nlp_llm.json")
    out_raw  = os.path.join(OUT_DIR, f"{stem}_nlp_llm.raw.txt")
    out_csv  = os.path.join(OUT_DIR, f"{stem}_nlp_imputed.csv")

    try:
        raw = _call_openrouter(messages)
        with open(out_raw,"w",encoding="utf-8") as f: f.write(raw)
        result = json.loads(raw)
    except Exception as e:
        print("LLM failed:", e)
        result = {"anomalies": []}

    # --- apply imputation ---
    if "anomalies" in result:
        for a in result["anomalies"]:
            imp = a.get("imputation", {})
            if imp.get("imputed") and imp.get("new_value") is not None:
                frame = int(a["frame"])
                new_val = float(imp["new_value"])
                df.loc[frame, col] = new_val

    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    with open(out_json,"w",encoding="utf-8") as f: json.dump(result,f,ensure_ascii=False,indent=2)
    print("Saved:", out_json)
    print("Saved:", out_csv)

if __name__ == "__main__":
    main()
