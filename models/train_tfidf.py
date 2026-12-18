"""
Mô hình 2 — TF-IDF (n-gram từ 1–2 + n-gram ký tự 2–5) + Logistic Regression.
Huấn luyện trên train, chọn C trên dev, báo cáo macro-F1 trên test, dự đoán bộ kiểm thử.
Không tách từ, chỉ chuyển chữ thường (giữ nguyên dấu, teencode, emoji).

Chạy:  python models/train_tfidf.py
"""
import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from common import load_vihsd, load_suite, save_predictions, save_vihsd_score, ID2LABEL, RESULTS

Xtr, ytr = load_vihsd("train")
Xdv, ydv = load_vihsd("dev")
Xte, yte = load_vihsd("test")

word = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
char = TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True)
Ftr = hstack([word.fit_transform(Xtr), char.fit_transform(Xtr)]).tocsr()
feat = lambda X: hstack([word.transform(X), char.transform(X)]).tocsr()
Fdv, Fte = feat(Xdv), feat(Xte)

best = None
for C in [0.5, 1, 2, 4, 8]:
    clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
    clf.fit(Ftr, ytr)
    f = f1_score(ydv, clf.predict(Fdv), average="macro")
    print(f"C={C:<4} dev macro-F1 = {f:.4f}")
    if best is None or f > best[0]:
        best = (f, C, clf)

_, C, clf = best
pte = clf.predict(Fte)
mf1 = f1_score(yte, pte, average="macro")
pc = f1_score(yte, pte, average=None, labels=[0, 1, 2])
print(f"Best C={C}. ViHSD test macro-F1 = {mf1:.4f}  per-class = {np.round(pc, 4)}")
save_vihsd_score("tfidf_lr", mf1, pc, f"C={C}, class_weight=balanced")

suite = load_suite()
proba = clf.predict_proba(feat([r["text"] for r in suite]))
pred = [ID2LABEL[int(i)] for i in proba.argmax(1)]
extra = [dict(p_clean=f"{p[0]:.4f}", p_offensive=f"{p[1]:.4f}", p_hate=f"{p[2]:.4f}") for p in proba]
print("->", save_predictions("tfidf_lr", suite, pred, extra))

# Trọng số: 15 đặc trưng đẩy mạnh nhất về mỗi lớp (dùng cho phần phân tích)
names = np.array([f"w:{n}" for n in word.get_feature_names_out()] + [f"c:{n}" for n in char.get_feature_names_out()])
with open(RESULTS / "tfidf_top_features.txt", "w", encoding="utf-8") as f:
    for k, lab in ID2LABEL.items():
        top = np.argsort(clf.coef_[k])[::-1][:15]
        f.write(f"{lab}: " + ", ".join(names[top]) + "\n")
joblib.dump(dict(word=word, char=char, clf=clf), RESULTS / "tfidf_lr.joblib")
