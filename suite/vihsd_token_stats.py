"""
Thống kê nhãn ViHSD của các bình luận chứa một từ/cụm từ đánh dấu (từ tục, từ xúc phạm).
Dùng làm căn cứ cho quy tắc gán expected_vihsd trong build_suite.py.

Chạy:  python vihsd_token_stats.py ../../vihsd   (thư mục chứa train.csv, dev.csv, test.csv)
Ghi:   vihsd_token_stats.csv
"""
import csv
import re
import sys
from collections import Counter

DATA = sys.argv[1] if len(sys.argv) > 1 else "../../vihsd"
LABEL = {"0": "CLEAN", "1": "OFFENSIVE", "2": "HATE"}

# Từ đánh dấu xuất hiện trong bộ kiểm thử -> regex (so khớp trên chữ thường)
TOKENS = {
    "vãi": r"\bvãi\b",
    "vl": r"\bvl\b",
    "vcl": r"\bvcl\b",
    "đm": r"\b(đm|dm)\b",
    "đéo": r"\b(đéo|đ[eé]o|deo)\b",
    "óc chó": r"óc chó",
    "như hạch": r"như hạch",
    "ngu": r"\bngu\b",
    "mất dạy": r"mất dạy",
    "láo": r"\bláo\b",
}
# Từ tục khác: loại các bình luận chứa chúng khi tính riêng cho từng từ
OTHER = r"\b(vl|vcl|vkl|vãi|đm|dm|đéo|đ[eé]o|địt|lồn|cặc|buồi|đụ|cc|cl|clm|đcm|dcm)\b|óc chó"

rows = []
for split in ["train", "dev", "test"]:
    with open(f"{DATA}/{split}.csv", encoding="utf-8-sig") as f:
        rows += list(csv.DictReader(f))

out = []
for tok, pat in TOKENS.items():
    labels = []
    for r in rows:
        t = r["free_text"].lower()
        if re.search(pat, t) and not re.search(OTHER, re.sub(pat, " ", t)):
            labels.append(LABEL[r["label_id"]])
    c, n = Counter(labels), len(labels)
    pct = {k: round(100 * c[k] / n, 1) if n else 0.0 for k in ["CLEAN", "OFFENSIVE", "HATE"]}
    out.append(dict(token=tok, n=n, **{f"pct_{k}": v for k, v in pct.items()}))
    print(f"{tok:10s} n={n:4d}  " + "  ".join(f"{k}={v:5.1f}%" for k, v in pct.items()))

with open("vihsd_token_stats.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
    w.writeheader()
    w.writerows(out)
