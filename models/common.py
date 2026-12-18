"""Tiện ích dùng chung: đọc ViHSD, đọc bộ kiểm thử, ghi dự đoán theo định dạng chuẩn."""
import csv
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]            # hsd-project-i/
DATA = Path(os.environ.get("VIHSD_DIR", ROOT.parent / "vihsd"))  # mặc định: Project I/vihsd
SUITE = ROOT / "suite" / "functional_suite_v1.csv"
RESULTS = ROOT / "results"

ID2LABEL = {0: "CLEAN", 1: "OFFENSIVE", 2: "HATE"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}


def load_vihsd(split):
    """Trả về (texts, labels) của một tập ViHSD: train / dev / test."""
    with open(DATA / f"{split}.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    texts = [(r["free_text"] or "").strip() for r in rows]
    labels = [int(r["label_id"]) for r in rows]
    return texts, labels


def load_suite():
    with open(SUITE, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def to_intent(vihsd_label):
    """Ánh xạ chính: chỉ HATE mới tính là công kích."""
    return "CONG_KICH" if vihsd_label == "HATE" else "KHONG"


def save_predictions(model_name, suite_rows, pred_labels, extra=None):
    """Ghi results/preds_<model>.csv: id, text, pred_vihsd, pred_intent (+ cột phụ)."""
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"preds_{model_name}.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        cols = ["id", "text", "pred_vihsd", "pred_intent"] + (list(extra[0].keys()) if extra else [])
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i, (r, p) in enumerate(zip(suite_rows, pred_labels)):
            row = dict(id=r["id"], text=r["text"], pred_vihsd=p, pred_intent=to_intent(p))
            if extra:
                row.update(extra[i])
            w.writerow(row)
    return out


def save_vihsd_score(model_name, macro_f1, per_class, note=""):
    """Ghi/ cập nhật results/vihsd_scores.csv (một dòng mỗi mô hình/seed)."""
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "vihsd_scores.csv"
    rows = []
    if path.exists():
        with open(path, encoding="utf-8-sig") as f:
            rows = [r for r in csv.DictReader(f) if r["model"] != model_name]
    rows.append(dict(model=model_name, macro_f1=f"{macro_f1:.4f}",
                     f1_clean=f"{per_class[0]:.4f}", f1_offensive=f"{per_class[1]:.4f}",
                     f1_hate=f"{per_class[2]:.4f}", note=note))
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
