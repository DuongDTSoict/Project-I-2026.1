"""
Mô hình 1 — Từ điển từ tục / từ xúc phạm ("máy đếm từ tục").
Không huấn luyện. Quy tắc:
  - có từ xúc phạm (INSULT)            -> HATE
  - chỉ có từ tục (PROFANITY)          -> OFFENSIVE
  - không có gì                        -> CLEAN
Từ điển viết tay; danh sách đầy đủ để ở đây cho minh bạch.

Chạy:  python models/lexicon.py
"""
import re
import numpy as np
from sklearn.metrics import f1_score
from common import load_vihsd, load_suite, save_predictions, save_vihsd_score, ID2LABEL

PROFANITY = ["vl", "vãi", "vcl", "vkl", "vcc", "đm", "dm", "đmm", "đcm", "dcm", "đéo", "đếch",
             "địt", "lồn", "cặc", "buồi", "đụ", "cc", "cl", "clm", "vđ", "đít", "chó má",
             "mẹ mày", "con mẹ", "đĩ", "cave", "như hạch", "cứt", "ỉa"]
INSULT = ["ngu", "đần", "óc chó", "óc lợn", "não chó", "mất dạy", "vô học", "láo", "khốn nạn",
          "súc vật", "thằng chó", "con chó", "đồ chó", "rác rưởi", "ngu si", "thiểu năng",
          "não cá vàng", "bố láo", "mất nết", "cút", "im mồm", "đồ điên", "thần kinh"]


def _compile(words):
    return re.compile(r"(?<!\w)(" + "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True)) + r")(?!\w)")


PROF_RE, INS_RE = _compile(PROFANITY), _compile(INSULT)


def predict(text):
    t = text.lower()
    if INS_RE.search(t):
        return "HATE"
    if PROF_RE.search(t):
        return "OFFENSIVE"
    return "CLEAN"


if __name__ == "__main__":
    texts, y = load_vihsd("test")
    pred = [predict(t) for t in texts]
    inv = {v: k for k, v in ID2LABEL.items()}
    p = [inv[x] for x in pred]
    mf1 = f1_score(y, p, average="macro")
    pc = f1_score(y, p, average=None, labels=[0, 1, 2])
    print(f"ViHSD test macro-F1 = {mf1:.4f}  per-class = {np.round(pc, 4)}")
    save_vihsd_score("lexicon", mf1, pc, "rule-based, no training")
    suite = load_suite()
    print("->", save_predictions("lexicon", suite, [predict(r["text"]) for r in suite]))
