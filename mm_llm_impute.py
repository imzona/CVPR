#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
detect_speed_anomalies_mm_llm_impute.py
---------------------------------------
Multimodal RAG (text + images).
LLM detects anomalies and performs imputation, writing results back to CSV.

輸出格式與 NLP 版一致：

{
  "file": "U11113024_scaled.csv",
  "fps": 60,
  "column": "ankle_speed_abs_cm_s",
  "frames_checked": [...],
  "anomalies": [
    {
      "frame": <int>,
      "rules_triggered": [...],
      "is_anomaly": true/false,
      "explanation": "...",
      "imputation": {
        "imputed": true/false,
        "method": "median|interpolation|...",
        "reason": "...",
        "new_value": <number|null>
      }
    },
    ...
  ]
}
"""

import os, io, json, base64, requests
import numpy as np, pandas as pd
from PIL import Image

# ========== CONFIG ==========
MODEL       = "openai/gpt-4o-mini"
INPUT_PATH  = "./StudentA_scaled.csv"
OUT_DIR     = "./out_speed"
FPS         = 60
RULE_TXT    = "./biomechanics_rag_rules.txt"

REF_IMG_DIR       = "./ref_images"
REF_CAPTIONS_JSON = os.path.join(REF_IMG_DIR, "ref_captions.json")

IMG_MAX_SIDE    = 640
JPEG_QUALITY    = 70
OPENROUTER_API  = "https://openrouter.ai/api/v1/chat/completions"
API_KEY         = os.getenv(
    "OPENROUTER_API_KEY",
    "sk-or-v1-xxx"
)
# ============================


def _encode_img(path: str) -> str:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = min(1.0, float(IMG_MAX_SIDE) / float(max(w, h)))
    if s < 1.0:
        img = img.resize((int(w * s), int(h * s)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def _load_imgs(limit: int = 6):
    if not os.path.isdir(REF_IMG_DIR):
        return []

    # 讀 caption
    captions = {}
    if os.path.isfile(REF_CAPTIONS_JSON):
        try:
            with open(REF_CAPTIONS_JSON, "r", encoding="utf-8") as f:
                captions = json.load(f)
        except Exception:
            captions = {}

    imgs = []
    for n in sorted(os.listdir(REF_IMG_DIR)):
        if n.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            p = os.path.join(REF_IMG_DIR, n)
            cap = captions.get(n, "")  
            imgs.append({
                "name": n,
                "caption": cap,
                "image_url": _encode_img(p)
            })
    return imgs[:limit]


def _read_txt(p: str) -> str:
    try:
        with open(p, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return "(RULES MISSING) If rules are missing, prefer not-anomaly and request more context."


def _call_openrouter(messages):
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
        "X-Title": "MM LLM Imputation (JSON schema like NLP)"
    }
    payload = {
        "model": MODEL,
        "temperature": 0.1,
        "max_tokens": 3000,
        "messages": messages,
        "response_format": {"type": "json_object"}
    }
    r = requests.post(OPENROUTER_API, headers=headers, json=payload, timeout=150)
    r.raise_for_status()
    data = r.json()
    return data["choices"][0]["message"]["content"]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    df = pd.read_csv(INPUT_PATH)
    col = "ankle_speed_abs_cm_s"
    if col not in df.columns:
        for c in df.columns:
            if pd.api.types.is_numeric_dtype(df[c]):
                col = c
                break

    y = df[col].astype(float).to_numpy()
    mu, sd = np.nanmean(y), np.nanstd(y)
    thr = mu + sd
    cand_idx = np.where(y > thr)[0].tolist()

    # Numeric bundle sent to the LLM
    bundle = {
        "file": os.path.basename(INPUT_PATH),
        "fps": FPS,
        "column": col,
        "frames_checked": cand_idx,
        "values": [float(v) for v in y]
    }

    rules = _read_txt(RULE_TXT)
    imgs  = _load_imgs()

    system_text = (
        "You are a Taekwondo biomechanics QA assistant.\n"
        "Use ONLY the provided rulebook text and the reference images.\n"
        "Task: detect anomalies in the ankle speed series and, when appropriate, "
        "propose temporally-smooth imputations.\n"
        "Output MUST be STRICT JSON with this schema:\n"
        "{\n"
        '  \"file\": \"<filename>\",\n'
        '  \"fps\": 60,\n'
        '  \"column\": \"ankle_speed_abs_cm_s\",\n'
        '  \"frames_checked\": [ ... ],\n'
        '  \"anomalies\": [\n'
        "    {\n"
        '      \"frame\": <int>,\n'
        '      \"rules_triggered\": [\"S1\",\"R1\",\"TS1\",...],\n'
        '      \"is_anomaly\": true/false,\n'
        '      \"explanation\": \"<=300 chars concise reason\",\n'
        '      \"imputation\": {\n'
        '         \"imputed\": true/false,\n'
        '         \"method\": \"median|interpolation|O1|O2|O3|null\",\n'
        '         \"reason\": \"TS1|TS2|TS3|TS4|null\",\n'
        '         \"new_value\": <number|null>\n'
        "      }\n"
        "    }\n"
        "  ]\n"
        "}\n"
        "If you are unsure, set is_anomaly=false and imputed=false.\n"
    )

    user_parts = [
        {"type": "text", "text": "Rulebook (RAG):\n" + rules},
        {"type": "text", "text": "Numeric bundle (candidates and full series):\n"
                                 + json.dumps(bundle, ensure_ascii=False, indent=2)}
    ]
    if imgs:
        user_parts.append({"type": "text", "text": "Reference images (correct Taekwondo kicks):"})
        for it in imgs:
            # Combine filename and caption as input to the LLM
            caption_line = f"Ref: {it['name']}"
            if it["caption"]:
                caption_line += f" — {it['caption']}"
            user_parts.append({"type": "text", "text": caption_line})
            user_parts.append({"type": "image_url", "image_url": {"url": it["image_url"]}})

    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_text}]},
        {"role": "user",   "content": user_parts}
    ]

    stem     = os.path.splitext(os.path.basename(INPUT_PATH))[0]
    out_json = os.path.join(OUT_DIR, f"{stem}_mm_llm.json")
    out_raw  = os.path.join(OUT_DIR, f"{stem}_mm_llm.raw.txt")
    out_csv  = os.path.join(OUT_DIR, f"{stem}_mm_imputed.csv")

    # ========== Invoke the LLM ==========
    try:
        raw = _call_openrouter(messages)
        with open(out_raw, "w", encoding="utf-8") as f:
            f.write(raw)
        result = json.loads(raw)
    except Exception as e:
        print("LLM failed:", e)
        result = {"anomalies": []}

    if "anomalies" in result and not any(
        k in result for k in ("file", "fps", "column", "frames_checked")
    ):
        result = {
            "file": os.path.basename(INPUT_PATH),
            "fps": FPS,
            "column": col,
            "frames_checked": cand_idx,
            "anomalies": result["anomalies"]
        }

    result.setdefault("file", os.path.basename(INPUT_PATH))
    result.setdefault("fps", FPS)
    result.setdefault("column", col)
    if "frames_checked" not in result:
        result["frames_checked"] = cand_idx

    if "anomalies" in result:
        for a in result["anomalies"]:
            imp = a.get("imputation", {})
            if imp.get("imputed") and imp.get("new_value") is not None:
                frame_idx = int(a["frame"])
                if 0 <= frame_idx < len(df):
                    df.loc[frame_idx, col] = float(imp["new_value"])

    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("Saved:", out_json)
    print("Saved:", out_csv)


if __name__ == "__main__":
    main()
