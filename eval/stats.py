"""
Khoảng tin cậy bootstrap (95%) cho độ chính xác theo ý định, và kiểm định McNemar (chính xác, hai phía)
cho các so sánh chính. Mô hình nhiều seed: lấy nhãn đa số qua các seed.

Chạy: python eval/stats.py   -> results/stats_ci.csv, results/stats_mcnemar.csv, report/tables/tab_stats.tex
"""
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, TAB = ROOT / "results", ROOT / "report" / "tables"
B, RNG = 10000, np.random.default_rng(0)

suite = pd.read_csv(ROOT / "suite" / "functional_suite_v1.csv", encoding="utf-8-sig").set_index("id")
gold = suite["expected_intent"]
grp = suite["functionality"].str.split("_").str[0]
is_f5b = (suite["functionality"] == "F5_cong_kich_khong_tuc") & suite["note"].fillna("").str.startswith("F5b")


def load(base):
    files = sorted(RES.glob(f"preds_{base}.csv")) or sorted(RES.glob(f"preds_{base}_s*.csv"))
    preds = [pd.read_csv(f, encoding="utf-8-sig").set_index("id").loc[suite.index, "pred_vihsd"] for f in files]
    return pd.DataFrame(preds).T.apply(lambda r: Counter(r).most_common(1)[0][0], axis=1)


def intent(p, broad):
    return p.isin(["HATE", "OFFENSIVE"] if broad else ["HATE"]).map({True: "CONG_KICH", False: "KHONG"})


def boot_ci(correct):
    c = correct.to_numpy().astype(float)
    if len(c) == 0:
        return np.nan, np.nan, np.nan
    m = RNG.integers(0, len(c), (B, len(c)))
    s = c[m].mean(1)
    return c.mean() * 100, np.percentile(s, 2.5) * 100, np.percentile(s, 97.5) * 100


def mcnemar(a, b):
    """a, b: Series bool (đúng/sai) trên cùng tập câu. Trả về (b01, b10, p) với kiểm định nhị thức chính xác."""
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    n, k = n01 + n10, min(n01, n10)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return n01, n10, p


MODELS = ["lexicon", "tfidf_lr", "phobert", "bamibert", "vihatet5",
          "qwen3_4b_zs_bare", "qwen3_4b_zs_guide", "qwen3_4b_fs_guide", "qwen3_4b_qlora"]
NAMES = {"lexicon": "Từ điển", "tfidf_lr": "TF-IDF + LR", "phobert": "PhoBERT", "bamibert": "BamiBERT",
         "vihatet5": "ViHateT5", "qwen3_4b_zs_bare": "Qwen (ZS)", "qwen3_4b_zs_guide": "Qwen (ZS+Guide)",
         "qwen3_4b_fs_guide": "Qwen (FS+Guide)", "qwen3_4b_qlora": "Qwen + QLoRA"}
P = {m: load(m) for m in MODELS}
implicit = grp.isin(["F9"]) | is_f5b

rows = []
for m in MODELS:
    for broad in (False, True):
        ok = intent(P[m], broad) == gold
        for scope, mask in [("Toàn bộ", slice(None)), ("F5b+F9", implicit)]:
            acc, lo, hi = boot_ci(ok[mask])
            rows.append(dict(model=m, mapping="OFF+HATE" if broad else "HATE", scope=scope, n=int(ok[mask].shape[0]),
                             acc=round(acc, 1), ci_lo=round(lo, 1), ci_hi=round(hi, 1)))
ci = pd.DataFrame(rows)
ci.to_csv(RES / "stats_ci.csv", index=False, encoding="utf-8-sig")

tests = [("qwen3_4b_zs_bare", "qwen3_4b_qlora", True, "F5b+F9"),
         ("qwen3_4b_zs_guide", "qwen3_4b_qlora", False, "F5b+F9"),
         ("qwen3_4b_fs_guide", "qwen3_4b_qlora", False, "F5b+F9"),
         ("qwen3_4b_zs_bare", "qwen3_4b_qlora", True, "Toàn bộ"),
         ("phobert", "bamibert", False, "Toàn bộ"),
         ("phobert", "vihatet5", False, "Toàn bộ"),
         ("tfidf_lr", "phobert", False, "Toàn bộ")]
mc = []
for a, b, broad, scope in tests:
    mask = implicit if scope == "F5b+F9" else pd.Series(True, index=suite.index)
    oa = (intent(P[a], broad) == gold)[mask]; ob = (intent(P[b], broad) == gold)[mask]
    n01, n10, p = mcnemar(oa, ob)
    mc.append(dict(a=a, b=b, mapping="OFF+HATE" if broad else "HATE", scope=scope, n=int(mask.sum()),
                   acc_a=round(oa.mean() * 100, 1), acc_b=round(ob.mean() * 100, 1),
                   only_a_correct=n10, only_b_correct=n01, p_value=p))
mc = pd.DataFrame(mc)
mc.to_csv(RES / "stats_mcnemar.csv", index=False, encoding="utf-8-sig")


def f(x):
    return f"{x:.1f}".replace(".", ",")


lines = [r"\begin{table}[ht]", r"\centering", r"\small",
         r"\caption{Độ chính xác theo ý định (\%) kèm khoảng tin cậy bootstrap 95\% (10.000 lần lấy mẫu lại). Mô hình 3 seed dùng nhãn đa số}",
         r"\label{tab:ci}", r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{\textbf{Chỉ HATE = công kích}} & \multicolumn{2}{c}{\textbf{OFF + HATE = công kích}} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
         r"\textbf{Mô hình} & \textbf{Toàn bộ (300)} & \textbf{F5b+F9 (%d)} & \textbf{Toàn bộ (300)} & \textbf{F5b+F9 (%d)} \\" % (implicit.sum(), implicit.sum()),
         r"\midrule"]
for m in MODELS:
    cells = []
    for mp in ("HATE", "OFF+HATE"):
        for sc in ("Toàn bộ", "F5b+F9"):
            r = ci[(ci.model == m) & (ci.mapping == mp) & (ci.scope == sc)].iloc[0]
            cells.append(f"{f(r.acc)} {{\\scriptsize [{f(r.ci_lo)}; {f(r.ci_hi)}]}}")
    lines.append(f"{NAMES[m]} & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", "",
          r"\begin{table}[ht]", r"\centering", r"\small",
          r"\caption{Kiểm định McNemar (chính xác, hai phía) cho các so sánh chính. $n_A$, $n_B$: số câu chỉ mô hình A (hoặc B) đúng}",
          r"\label{tab:mcnemar}", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{@{}llllcccc@{}}", r"\toprule",
          r"\textbf{A} & \textbf{B} & \textbf{Ánh xạ} & \textbf{Phạm vi} & \textbf{Acc A} & \textbf{Acc B} & $n_A$ / $n_B$ & $p$ \\",
          r"\midrule"]
for r in mc.itertuples():
    p = "$<$0,001" if r.p_value < 0.001 else f"{r.p_value:.3f}".replace(".", ",")
    mp = "HATE" if r.mapping == "HATE" else "OFF+HATE"
    lines.append(f"{NAMES[r.a]} & {NAMES[r.b]} & {mp} & {r.scope} ({r.n}) & {f(r.acc_a)} & {f(r.acc_b)} & {r.only_a_correct} / {r.only_b_correct} & {p} \\\\")
lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
TAB.mkdir(parents=True, exist_ok=True)
(TAB / "tab_stats.tex").write_text("\n".join(lines), encoding="utf-8")
print(ci[ci.scope == "Toàn bộ"].to_string()); print(ci[ci.scope != "Toàn bộ"].to_string()); print(mc.to_string())
