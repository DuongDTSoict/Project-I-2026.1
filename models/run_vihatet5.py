"""
Mô hình 5 — ViHateT5-base-HSD (checkpoint công khai, không huấn luyện thêm).
Tiền tố 'hate-speech-detection: ' -> mô hình sinh ra nhãn dạng chữ (CLEAN / OFFENSIVE / HATE).
Chạy được trên CPU (chậm hơn GPU), tự dùng GPU nếu có.

Chạy:  python models/run_vihatet5.py            # ViHSD test + bộ kiểm thử
       python models/run_vihatet5.py --suite-only
"""
import argparse
import time
from collections import Counter

import numpy as np
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from common import load_vihsd, load_suite, save_predictions, save_vihsd_score, LABEL2ID

MODEL = "tarudesu/ViHateT5-base-HSD"
PREFIX = "hate-speech-detection: "

ap = argparse.ArgumentParser()
ap.add_argument("--suite-only", action="store_true")
ap.add_argument("--batch", type=int, default=32)
args = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL).to(dev).eval()


def normalize(out):
    o = out.strip().upper()
    for lab in ["OFFENSIVE", "HATE", "CLEAN"]:
        if lab in o:
            return lab
    return "UNPARSED"


@torch.no_grad()
def predict(texts):
    raw = []
    for i in range(0, len(texts), args.batch):
        batch = [PREFIX + t for t in texts[i:i + args.batch]]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)
        out = model.generate(**enc, max_length=8)
        raw += tok.batch_decode(out, skip_special_tokens=True)
    return raw


if not args.suite_only:
    texts, y = load_vihsd("test")
    t0 = time.time()
    raw = predict(texts)
    labs = [normalize(r) for r in raw]
    print("Raw outputs:", Counter(raw).most_common(6), f"({time.time() - t0:.0f}s)")
    p = [LABEL2ID.get(l, 0) for l in labs]  # UNPARSED -> CLEAN (đếm riêng bên dưới)
    mf1 = f1_score(y, p, average="macro")
    pc = f1_score(y, p, average=None, labels=[0, 1, 2])
    print(f"ViHSD test macro-F1 = {mf1:.4f}  per-class = {np.round(pc, 4)}  unparsed = {labs.count('UNPARSED')}")
    save_vihsd_score("vihatet5", mf1, pc, "public checkpoint, already fine-tuned on ViHSD train")

suite = load_suite()
raw = predict([r["text"] for r in suite])
labs = [normalize(r) for r in raw]
print("Suite outputs:", Counter(labs))
print("->", save_predictions("vihatet5", suite, [l if l != "UNPARSED" else "CLEAN" for l in labs],
                             [dict(raw_output=r) for r in raw]))
