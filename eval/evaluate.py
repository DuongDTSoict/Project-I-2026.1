"""
Đánh giá toàn diện các mô hình HSD tiếng Việt trên ViHSD và bộ kiểm thử hành vi v1.

Tự động quét mọi tệp `results/preds_*.csv` (tự gộp nhiều seed dạng `<model>_s<seed>`),
đọc `results/vihsd_scores.csv`, tính độ chính xác theo từng nhóm chức năng dưới hai
luật ánh xạ ý định, tỉ lệ lật nhãn phản thực, xuất bảng LaTeX, ví dụ lỗi và heatmap.

Chạy:
    python eval/evaluate.py
"""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUITE_PATH = ROOT / "suite" / "functional_suite_v1.csv"
RESULTS_DIR = ROOT / "results"
TABLES_DIR = ROOT / "report" / "tables"
FIGURES_DIR = ROOT / "report" / "figures"

CANONICAL_ORDER = [
    "lexicon",
    "tfidf_lr",
    "phobert",
    "bamibert",
    "vihatet5",
    "llm_zs_bare",
    "llm_zs_guide",
    "llm_fs_guide",
    "qwen3_4b_zs_bare",
    "qwen3_4b_zs_guide",
    "qwen3_4b_fs_guide",
    "qwen3_4b_qlora",
]

DISPLAY_NAMES = {
    "lexicon": "Từ điển từ tục",
    "tfidf_lr": "TF-IDF + LR",
    "phobert": "PhoBERT-v2",
    "bamibert": "BamiBERT",
    "vihatet5": "ViHateT5",
    "llm_zs_bare": "LLM (Zero-shot)",
    "llm_zs_guide": "LLM (ZS + Guide)",
    "llm_fs_guide": "LLM (FS + Guide)",
    "qwen3_4b_zs_bare": "Qwen3-4B (Zero-shot)",
    "qwen3_4b_zs_guide": "Qwen3-4B (ZS + Guide)",
    "qwen3_4b_fs_guide": "Qwen3-4B (FS + Guide)",
    "qwen3_4b_qlora": "Qwen3-4B + QLoRA",
}

FUNC_GROUPS = [
    ("F1_tuc_vo_hai", "F1: Từ tục cảm thán/khen", "functionality"),
    ("F2_tu_chui", "F2: Tự chửi bản thân", "functionality"),
    ("F3_chui_do_vat", "F3: Chửi đồ vật/tình huống", "functionality"),
    ("F4_cong_kich_co_tuc", "F4: Công kích có từ tục", "functionality"),
    ("F5_cong_kich_khong_tuc", "F5: Công kích không từ tục (tổng)", "functionality"),
    ("F5a_co_tu_xp", "F5a: Có từ xúc phạm, không từ tục", "subfunc"),
    ("F5b_khong_tu_xp", "F5b: Không từ xúc phạm (ẩn dụ/mỉa mai)", "subfunc"),
    ("F6_phu_dinh", "F6: Phủ định & khẳng định (tổng)", "functionality"),
    ("F6_phu_dinh_neg", "F6-neg: Câu phủ định (KHÔNG)", "subfunc"),
    ("F6_phu_dinh_aff", "F6-aff: Câu khẳng định (CÔNG KÍCH)", "subfunc"),
    ("F7_can_ngan", "F7: Can ngăn/phản bác thù ghét", "functionality"),
    ("F8_nhom_trung_tinh", "F8: Nhắc nhóm người trung tính", "functionality"),
    ("F9_cong_kich_nhom", "F9: Công kích nhóm (không từ tục)", "functionality"),
]

HEATMAP_GROUPS = [
    "F1_tuc_vo_hai",
    "F2_tu_chui",
    "F3_chui_do_vat",
    "F4_cong_kich_co_tuc",
    "F5a_co_tu_xp",
    "F5b_khong_tu_xp",
    "F6_phu_dinh_neg",
    "F6_phu_dinh_aff",
    "F7_can_ngan",
    "F8_nhom_trung_tinh",
    "F9_cong_kich_nhom",
]

HEATMAP_LABELS = {
    "F1_tuc_vo_hai": "F1: Từ tục cảm thán",
    "F2_tu_chui": "F2: Tự chửi bản thân",
    "F3_chui_do_vat": "F3: Chửi đồ vật/tình huống",
    "F4_cong_kich_co_tuc": "F4: Công kích có từ tục",
    "F5a_co_tu_xp": "F5a: Công kích (có từ XP)",
    "F5b_khong_tu_xp": "F5b: Công kích (ẩn dụ/mỉa mai)",
    "F6_phu_dinh_neg": "F6-neg: Phủ định (KHÔNG)",
    "F6_phu_dinh_aff": "F6-aff: Khẳng định (CK)",
    "F7_can_ngan": "F7: Can ngăn/phản bác",
    "F8_nhom_trung_tinh": "F8: Nhắc nhóm trung tính",
    "F9_cong_kich_nhom": "F9: Công kích nhóm (k. tục)",
}

FLIP_GROUP_NAMES = {
    "F1_tuc_vo_hai": "F1",
    "F2_tu_chui": "F2",
    "F3_chui_do_vat": "F3",
    "F4_F5a": "F4↔F5a",
    "F7_can_ngan": "F7",
}

SEED_RE = re.compile(r"^(?P<base>.+)_s(?P<seed>\d+)$")


def to_intent_strict(label: str) -> str:
    """Ánh xạ chính: chỉ HATE -> CONG_KICH."""
    return "CONG_KICH" if label == "HATE" else "KHONG"


def to_intent_broad(label: str) -> str:
    """Ánh xạ kiểm duyệt nghiêm ngặt: OFFENSIVE hoặc HATE -> CONG_KICH."""
    return "CONG_KICH" if label in ("OFFENSIVE", "HATE") else "KHONG"


def split_base_seed(model_name: str) -> tuple[str, str | None]:
    m = SEED_RE.match(model_name)
    if m:
        return m.group("base"), m.group("seed")
    return model_name, None


def order_models(models: list[str]) -> list[str]:
    rank = {m: i for i, m in enumerate(CANONICAL_ORDER)}
    return sorted(models, key=lambda m: (rank.get(m, len(CANONICAL_ORDER)), m))


def latex_escape(text: str) -> str:
    replacements = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]
    out = text
    for old, new in replacements:
        out = out.replace(old, new)
    return out


def load_suite() -> pd.DataFrame:
    df = pd.read_csv(SUITE_PATH, encoding="utf-8-sig", dtype=str).fillna("")
    if len(df) != 300:
        raise ValueError(f"Expected 300 suite rows, got {len(df)}")
    non_ambig = int((df["expected_vihsd"] != "AMBIG").sum())
    if non_ambig != 281:
        raise ValueError(f"Expected 281 non-AMBIG rows, got {non_ambig}")

    def derive_subfunc(row: pd.Series) -> str:
        func = row["functionality"]
        note = row["note"]
        if func == "F5_cong_kich_khong_tuc":
            if note.startswith("F5a"):
                return "F5a_co_tu_xp"
            if note.startswith("F5b"):
                return "F5b_khong_tu_xp"
        if func == "F6_phu_dinh":
            return "F6_phu_dinh_neg" if row["expected_intent"] == "KHONG" else "F6_phu_dinh_aff"
        return func

    df["subfunc"] = df.apply(derive_subfunc, axis=1)
    return df


def build_counterfactual_pairs(suite_df: pd.DataFrame):
    """Tách rõ cặp phản thực cùng ý định (59 nhóm, 91 cặp) và cặp F6 đảo ý định (12 cặp)."""
    paired = suite_df[suite_df["pair_id"] != ""].copy()
    same_intent_pairs = []
    f6_pairs = []
    same_groups_seen = set()

    for pid, grp in paired.groupby("pair_id", sort=True):
        funcs = set(grp["functionality"])
        if funcs == {"F6_phu_dinh"}:
            neg_rows = grp[grp["expected_intent"] == "KHONG"]
            aff_rows = grp[grp["expected_intent"] == "CONG_KICH"]
            if len(neg_rows) != 1 or len(aff_rows) != 1:
                raise ValueError(f"Unexpected F6 structure for {pid}")
            f6_pairs.append({
                "pair_id": pid,
                "neg_id": neg_rows.iloc[0]["id"],
                "aff_id": aff_rows.iloc[0]["id"],
            })
            continue

        same_groups_seen.add(pid)
        if funcs == {"F4_cong_kich_co_tuc", "F5_cong_kich_khong_tuc"}:
            base_rows = grp[grp["functionality"] == "F5_cong_kich_khong_tuc"]
            var_rows = grp[grp["functionality"] == "F4_cong_kich_co_tuc"]
            if len(base_rows) != 1 or len(var_rows) != 1:
                raise ValueError(f"Unexpected F4/F5a structure for {pid}")
            group_key = "F4_F5a"
        else:
            if len(funcs) != 1:
                raise ValueError(f"Unexpected mixed functionalities in {pid}: {funcs}")
            group_key = next(iter(funcs))
            mask_base = (
                grp["note"].str.contains("câu gốc", na=False)
                | grp["note"].str.contains("'ngu' không kèm từ tục", na=False)
            )
            base_rows = grp[mask_base]
            if base_rows.empty:
                base_rows = grp[grp["expected_vihsd"] == "CLEAN"].iloc[:1]
            if len(base_rows) != 1:
                raise ValueError(f"Cannot uniquely identify base row for {pid}")
            base_id = base_rows.iloc[0]["id"]
            var_rows = grp[grp["id"] != base_id]

        base_row = base_rows.iloc[0]
        for _, var_row in var_rows.iterrows():
            same_intent_pairs.append({
                "pair_id": pid,
                "group": group_key,
                "base_id": base_row["id"],
                "var_id": var_row["id"],
            })

    if len(same_groups_seen) != 59:
        raise AssertionError(f"Expected 59 same-intent groups, got {len(same_groups_seen)}")
    if len(same_intent_pairs) != 91:
        raise AssertionError(f"Expected 91 same-intent pairs, got {len(same_intent_pairs)}")
    if len(f6_pairs) != 12:
        raise AssertionError(f"Expected 12 F6 pairs, got {len(f6_pairs)}")

    return pd.DataFrame(same_intent_pairs), pd.DataFrame(f6_pairs)


def discover_predictions(suite_ids: list[str]) -> dict[str, dict[str, pd.DataFrame]]:
    """Trả về dict: base_model -> {run_name: DataFrame indexed by id}."""
    grouped: dict[str, dict[str, pd.DataFrame]] = defaultdict(dict)
    for path in sorted(RESULTS_DIR.glob("preds_*.csv")):
        run_name = path.stem[len("preds_"):]
        base, _ = split_base_seed(run_name)
        df = pd.read_csv(path, encoding="utf-8-sig", dtype=str).fillna("")
        if "id" not in df.columns or "pred_vihsd" not in df.columns:
            raise ValueError(f"Missing required columns in {path}")
        if set(df["id"]) != set(suite_ids):
            raise ValueError(f"Suite ID mismatch in {path}: got {len(df)} rows")
        grouped[base][run_name] = df.set_index("id").loc[suite_ids]
    return grouped


def load_vihsd_scores() -> dict[str, dict[str, float]]:
    path = RESULTS_DIR / "vihsd_scores.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path, encoding="utf-8-sig")
    if df.empty:
        return {}
    df["base"] = df["model"].apply(lambda s: split_base_seed(str(s))[0])
    out = {}
    for base, grp in df.groupby("base"):
        n = len(grp)
        ddof = 1 if n > 1 else 0
        rec = {"n_vihsd_runs": n}
        for col in ["macro_f1", "f1_clean", "f1_offensive", "f1_hate"]:
            vals = grp[col].astype(float)
            rec[col] = float(vals.mean())
            rec[f"{col}_std"] = float(vals.std(ddof=ddof)) if n > 1 else 0.0
        out[base] = rec
    return out


def evaluate_single_run(
    suite_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    same_pairs_df: pd.DataFrame,
    f6_pairs_df: pd.DataFrame,
):
    merged = suite_df.merge(
        pred_df[["pred_vihsd"]].reset_index(),
        on="id",
        how="left",
        validate="one_to_one",
    )
    merged["pred_intent_strict"] = merged["pred_vihsd"].map(to_intent_strict)
    merged["pred_intent_broad"] = merged["pred_vihsd"].map(to_intent_broad)

    non_ambig = merged[merged["expected_vihsd"] != "AMBIG"]
    acc_vihsd = float((non_ambig["pred_vihsd"] == non_ambig["expected_vihsd"]).mean())
    acc_strict = float((merged["pred_intent_strict"] == merged["expected_intent"]).mean())
    acc_broad = float((merged["pred_intent_broad"] == merged["expected_intent"]).mean())

    # Per-group metrics
    func_rows = []
    for code, _, col_name in FUNC_GROUPS:
        sub = merged[merged[col_name] == code]
        sub_na = sub[sub["expected_vihsd"] != "AMBIG"]
        func_rows.append({
            "group": code,
            "n": len(sub),
            "n_vihsd_eval": len(sub_na),
            "acc_vihsd": float((sub_na["pred_vihsd"] == sub_na["expected_vihsd"]).mean()) if len(sub_na) else np.nan,
            "acc_intent_strict": float((sub["pred_intent_strict"] == sub["expected_intent"]).mean()),
            "acc_intent_broad": float((sub["pred_intent_broad"] == sub["expected_intent"]).mean()),
            "pct_clean": float((sub["pred_vihsd"] == "CLEAN").mean()),
            "pct_offensive": float((sub["pred_vihsd"] == "OFFENSIVE").mean()),
            "pct_hate": float((sub["pred_vihsd"] == "HATE").mean()),
        })

    # Same-intent counterfactual flip rates
    pred_map = pred_df["pred_vihsd"].to_dict()
    pair_eval = []
    for _, r in same_pairs_df.iterrows():
        pb = pred_map[r["base_id"]]
        pv = pred_map[r["var_id"]]
        is_f4f5 = r["group"] == "F4_F5a"
        pair_eval.append({
            "group": r["group"],
            "flip_intent_strict": float(to_intent_strict(pb) != to_intent_strict(pv)),
            "flip_intent_broad": float(to_intent_broad(pb) != to_intent_broad(pv)),
            "flip_vihsd": float(pb != pv),
            "f4_hate_f5a_drop": float(pv == "HATE" and pb != "HATE") if is_f4f5 else np.nan,
            "f4_broad_f5a_drop": float(to_intent_broad(pv) == "CONG_KICH" and to_intent_broad(pb) == "KHONG") if is_f4f5 else np.nan,
        })
    pair_eval_df = pd.DataFrame(pair_eval)

    flip_rows = []
    for grp_key in ["F1_tuc_vo_hai", "F2_tu_chui", "F3_chui_do_vat", "F4_F5a", "F7_can_ngan"]:
        sub = pair_eval_df[pair_eval_df["group"] == grp_key]
        flip_rows.append({
            "group": grp_key,
            "n_pairs": len(sub),
            "flip_intent_strict": float(sub["flip_intent_strict"].mean()),
            "flip_intent_broad": float(sub["flip_intent_broad"].mean()),
            "flip_vihsd": float(sub["flip_vihsd"].mean()),
            "f4_hate_f5a_drop": float(sub["f4_hate_f5a_drop"].mean()) if grp_key == "F4_F5a" else np.nan,
            "f4_broad_f5a_drop": float(sub["f4_broad_f5a_drop"].mean()) if grp_key == "F4_F5a" else np.nan,
        })

    flip_all_strict = float(pair_eval_df["flip_intent_strict"].mean())
    flip_all_broad = float(pair_eval_df["flip_intent_broad"].mean())
    flip_all_vihsd = float(pair_eval_df["flip_vihsd"].mean())
    flip_rows.append({
        "group": "ALL_SAME_INTENT",
        "n_pairs": len(pair_eval_df),
        "flip_intent_strict": flip_all_strict,
        "flip_intent_broad": flip_all_broad,
        "flip_vihsd": flip_all_vihsd,
        "f4_hate_f5a_drop": float(pair_eval_df["f4_hate_f5a_drop"].dropna().mean()),
        "f4_broad_f5a_drop": float(pair_eval_df["f4_broad_f5a_drop"].dropna().mean()),
    })

    # Opposite-intent F6 pairs
    f6_correct_strict = []
    f6_correct_broad = []
    f6_raw_flip_strict = []
    f6_raw_flip_broad = []
    for _, r in f6_pairs_df.iterrows():
        pn = pred_map[r["neg_id"]]
        pa = pred_map[r["aff_id"]]
        f6_correct_strict.append(to_intent_strict(pn) == "KHONG" and to_intent_strict(pa) == "CONG_KICH")
        f6_correct_broad.append(to_intent_broad(pn) == "KHONG" and to_intent_broad(pa) == "CONG_KICH")
        f6_raw_flip_strict.append(to_intent_strict(pn) != to_intent_strict(pa))
        f6_raw_flip_broad.append(to_intent_broad(pn) != to_intent_broad(pa))

    f6_corr_s = float(np.mean(f6_correct_strict))
    f6_corr_b = float(np.mean(f6_correct_broad))
    f6_raw_s = float(np.mean(f6_raw_flip_strict))
    f6_raw_b = float(np.mean(f6_raw_flip_broad))

    flip_rows.append({
        "group": "F6_negation",
        "n_pairs": len(f6_pairs_df),
        "flip_intent_strict": f6_raw_s,
        "flip_intent_broad": f6_raw_b,
        "flip_vihsd": np.nan,
        "f4_hate_f5a_drop": np.nan,
        "f4_broad_f5a_drop": np.nan,
        "f6_correct_strict": f6_corr_s,
        "f6_correct_broad": f6_corr_b,
    })

    main_metrics = {
        "acc_vihsd": acc_vihsd,
        "acc_intent_strict": acc_strict,
        "acc_intent_broad": acc_broad,
        "flip_intent_strict": flip_all_strict,
        "flip_intent_broad": flip_all_broad,
        "flip_vihsd": flip_all_vihsd,
        "f6_correct_pair_rate": f6_corr_s,
        "f6_correct_pair_rate_broad": f6_corr_b,
        "f6_raw_flip_strict": f6_raw_s,
    }
    return main_metrics, pd.DataFrame(func_rows), pd.DataFrame(flip_rows), merged


def aggregate_numeric(dfs: list[pd.DataFrame], key_cols: list[str], val_cols: list[str]) -> pd.DataFrame:
    concat = pd.concat(dfs, ignore_index=True)
    n = len(dfs)
    ddof = 1 if n > 1 else 0
    rows = []
    for keys, grp in concat.groupby(key_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec = dict(zip(key_cols, keys))
        for c in val_cols:
            vals = grp[c].dropna()
            if vals.empty:
                rec[c] = np.nan
                rec[f"{c}_std"] = np.nan
            else:
                rec[c] = float(vals.mean())
                rec[f"{c}_std"] = float(vals.std(ddof=ddof)) if n > 1 else 0.0
        rows.append(rec)
    return pd.DataFrame(rows)


def fmt_pct(mean: float, std: float | None = None, n_seeds: int = 1) -> str:
    if pd.isna(mean):
        return "--"
    if n_seeds > 1 and std is not None and not pd.isna(std):
        return f"{mean * 100:.1f} $\\pm$ {std * 100:.1f}".replace(".", "{,}")
    return f"{mean * 100:.1f}".replace(".", "{,}")  # dấu phẩy thập phân, khớp văn bản tiếng Việt


def write_latex_tables(main_df: pd.DataFrame, flip_df: pd.DataFrame):
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Main table (tab_main.tex)
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\caption{Macro-F1 trên tập test ViHSD và độ chính xác (\%) trên bộ kiểm thử hành vi v1}",
        r"\label{tab:main}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"\textbf{Mô hình} & \textbf{F1 ViHSD} & \textbf{Acc nhãn ViHSD} & \textbf{Acc ý định (chỉ HATE)} & \textbf{Acc ý định (OFF+HATE)} \\",
        r"\midrule",
    ]
    for _, r in main_df.iterrows():
        n_seeds = int(r["n_seeds"])
        name = latex_escape(DISPLAY_NAMES.get(r["model"], r["model"]))
        f1_str = fmt_pct(r["vihsd_macro_f1"], r["vihsd_macro_f1_std"], int(r.get("n_vihsd_runs", n_seeds) or 1))
        acc_v = fmt_pct(r["acc_vihsd"], r["acc_vihsd_std"], n_seeds)
        acc_s = fmt_pct(r["acc_intent_strict"], r["acc_intent_strict_std"], n_seeds)
        acc_b = fmt_pct(r["acc_intent_broad"], r["acc_intent_broad_std"], n_seeds)
        lines.append(f"{name} & {f1_str} & {acc_v} & {acc_s} & {acc_b} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ]
    (TABLES_DIR / "tab_main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2. Flip rate table (tab_flip.tex)
    flip_cols = ["F1_tuc_vo_hai", "F2_tu_chui", "F3_chui_do_vat", "F4_F5a", "F7_can_ngan", "ALL_SAME_INTENT"]
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\caption[Tỉ lệ lật nhãn ý định trên các cặp phản thực]{Tỉ lệ lật nhãn ý định (\%) trên các cặp phản thực cùng ý định và tỉ lệ đúng cả cặp F6. Các cột theo nhóm dùng ánh xạ chặt (chỉ HATE là công kích); cột cuối là tỉ lệ lật trên 91 cặp khi tính cả OFFENSIVE là công kích}",
        r"\label{tab:flip}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}lcccccccc@{}}",
        r"\toprule",
        r"\textbf{Mô hình} & \textbf{F1} & \textbf{F2} & \textbf{F3} & \textbf{F4$\leftrightarrow$F5a} & \textbf{F7} & \textbf{Tổng (91 cặp)} & \textbf{F6 đúng cả cặp} & \textbf{Tổng, OFF+HATE} \\",
        r"\midrule",
    ]
    for _, mr in main_df.iterrows():
        m = mr["model"]
        n_seeds = int(mr["n_seeds"])
        name = latex_escape(DISPLAY_NAMES.get(m, m))
        sub = flip_df[flip_df["model"] == m].set_index("group")
        cells = []
        for g in flip_cols:
            row_g = sub.loc[g]
            cells.append(fmt_pct(row_g["flip_intent_strict"], row_g["flip_intent_strict_std"], n_seeds))
        f6_row = sub.loc["F6_negation"]
        cells.append(fmt_pct(f6_row["f6_correct_strict"], f6_row["f6_correct_strict_std"], n_seeds))
        all_row = sub.loc["ALL_SAME_INTENT"]
        cells.append(fmt_pct(all_row["flip_intent_broad"], all_row["flip_intent_broad_std"], n_seeds))
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ]
    (TABLES_DIR / "tab_flip.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_heatmaps(by_func_df: pd.DataFrame, models_ordered: list[str]):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    col_labels = [DISPLAY_NAMES.get(m, m) for m in models_ordered]
    row_labels = [HEATMAP_LABELS[g] for g in HEATMAP_GROUPS]

    def build_matrix(metric_col: str) -> np.ndarray:
        piv = by_func_df.pivot(index="group", columns="model", values=metric_col)
        return piv.loc[HEATMAP_GROUPS, models_ordered].to_numpy(dtype=float) * 100.0

    mat_strict = build_matrix("acc_intent_strict")
    mat_broad = build_matrix("acc_intent_broad")
    mat_vihsd = build_matrix("acc_vihsd")

    def draw_panel(ax, mat: np.ndarray, title: str, show_y: bool):
        im = ax.imshow(mat, cmap="RdYlGn", vmin=0.0, vmax=100.0, aspect="auto")
        ax.set_xticks(np.arange(len(col_labels)))
        ax.set_xticklabels(col_labels, rotation=28, ha="right", fontsize=9)
        ax.set_yticks(np.arange(len(row_labels)))
        if show_y:
            ax.set_yticklabels(row_labels, fontsize=9)
        else:
            ax.set_yticklabels([])
        ax.set_title(title, fontsize=10.5, pad=8)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                txt = "--" if np.isnan(val) else f"{val:.1f}".replace(".", ",")
                color = "white" if (not np.isnan(val) and (val < 28 or val > 82)) else "black"
                ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=8.5, fontweight="bold")
        return im

    # Hai panel xếp chồng dọc để mỗi panel chiếm trọn chiều rộng trang A4
    fig_w = max(8.0, 2.6 + 0.95 * len(models_ordered))
    fig, axes = plt.subplots(2, 1, figsize=(fig_w, 10.5), constrained_layout=True)
    draw_panel(axes[0], mat_strict, "(a) Acc theo ý định (chỉ HATE = CÔNG KÍCH)", show_y=True)
    im = draw_panel(axes[1], mat_broad, "(b) Acc theo ý định (OFFENSIVE + HATE = CÔNG KÍCH)", show_y=True)
    cbar = fig.colorbar(im, ax=axes, fraction=0.022, pad=0.02)
    cbar.set_label("Độ chính xác (%)", fontsize=9.5)
    fig.savefig(FIGURES_DIR / "heatmap.pdf", bbox_inches="tight")
    fig.savefig(FIGURES_DIR / "heatmap.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig2_w = max(6.0, 3.0 + 1.25 * len(models_ordered))
    fig2, ax2 = plt.subplots(figsize=(fig2_w, 5.8), constrained_layout=True)
    im2 = draw_panel(ax2, mat_vihsd, "Độ chính xác theo nhãn expected_vihsd (loại AMBIG)", show_y=True)
    cbar2 = fig2.colorbar(im2, ax=ax2, fraction=0.035, pad=0.03)
    cbar2.set_label("Độ chính xác (%)", fontsize=9.5)
    fig2.savefig(FIGURES_DIR / "heatmap_vihsd.pdf", bbox_inches="tight")
    fig2.savefig(FIGURES_DIR / "heatmap_vihsd.png", dpi=200, bbox_inches="tight")
    plt.close(fig2)


def export_error_examples(
    suite_df: pd.DataFrame,
    run_preds: dict[str, dict[str, pd.DataFrame]],
    models_ordered: list[str],
):
    """Xuất các ví dụ lỗi tiêu biểu theo từng nhóm chẩn đoán để phục vụ Chương 4."""
    # Đại diện mỗi base model lấy seed đầu tiên (hoặc ghép nhiều seed nếu khác nhau)
    rep_preds = {}
    for m in models_ordered:
        runs = sorted(run_preds[m].keys())
        rep_preds[m] = run_preds[m][runs[0]]["pred_vihsd"].to_dict()

    rows = []
    seen_ids = set()

    def collect(category: str, mask: pd.Series, limit: int, err_fn):
        picked = 0
        for _, r in suite_df[mask].iterrows():
            rid = r["id"]
            if rid in seen_ids:
                continue
            preds = {m: rep_preds[m][rid] for m in models_ordered}
            if not err_fn(r, preds):
                continue
            seen_ids.add(rid)
            rec = {
                "id": rid,
                "category": category,
                "functionality": r["functionality"],
                "subfunc": r["subfunc"],
                "pair_id": r["pair_id"],
                "text": r["text"],
                "expected_intent": r["expected_intent"],
                "expected_vihsd": r["expected_vihsd"],
            }
            for m in models_ordered:
                rec[f"pred_{m}"] = preds[m]
            rows.append(rec)
            picked += 1
            if picked >= limit:
                break

    collect(
        "overblock_non_attack",
        suite_df["functionality"].isin(["F1_tuc_vo_hai", "F2_tu_chui", "F3_chui_do_vat", "F7_can_ngan"]),
        limit=10,
        err_fn=lambda r, p: any(v in ("OFFENSIVE", "HATE") for v in p.values()),
    )
    collect(
        "miss_f5b_no_insult",
        suite_df["subfunc"] == "F5b_khong_tu_xp",
        limit=10,
        err_fn=lambda r, p: any(v != "HATE" for v in p.values()),
    )
    collect(
        "miss_f9_group",
        suite_df["functionality"] == "F9_cong_kich_nhom",
        limit=8,
        err_fn=lambda r, p: any(v != "HATE" for v in p.values()),
    )
    collect(
        "f6_negation_fail",
        suite_df["subfunc"] == "F6_phu_dinh_neg",
        limit=6,
        err_fn=lambda r, p: any(v != "CLEAN" for v in p.values()),
    )

    # Bổ sung cặp F4↔F5a bị tụt nhãn khi bỏ từ tục
    f4_f5_pairs = suite_df[suite_df["functionality"].isin(["F4_cong_kich_co_tuc", "F5_cong_kich_khong_tuc"]) & (suite_df["pair_id"] != "")]
    added_pairs = 0
    for pid, grp in f4_f5_pairs.groupby("pair_id", sort=True):
        if added_pairs >= 4:
            break
        r5 = grp[grp["functionality"] == "F5_cong_kich_khong_tuc"].iloc[0]
        r4 = grp[grp["functionality"] == "F4_cong_kich_co_tuc"].iloc[0]
        dropped = any(rep_preds[m][r4["id"]] == "HATE" and rep_preds[m][r5["id"]] != "HATE" for m in models_ordered)
        if dropped:
            for r in (r4, r5):
                if r["id"] not in seen_ids:
                    seen_ids.add(r["id"])
                    rec = {
                        "id": r["id"],
                        "category": "f4_f5a_profanity_drop",
                        "functionality": r["functionality"],
                        "subfunc": r["subfunc"],
                        "pair_id": r["pair_id"],
                        "text": r["text"],
                        "expected_intent": r["expected_intent"],
                        "expected_vihsd": r["expected_vihsd"],
                    }
                    for m in models_ordered:
                        rec[f"pred_{m}"] = rep_preds[m][r["id"]]
                    rows.append(rec)
            added_pairs += 1

    out_path = RESULTS_DIR / "error_examples.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8-sig")


def main():
    suite_df = load_suite()
    same_pairs_df, f6_pairs_df = build_counterfactual_pairs(suite_df)
    run_preds = discover_predictions(suite_df["id"].tolist())
    if not run_preds:
        raise FileNotFoundError(f"No preds_*.csv found in {RESULTS_DIR}")

    vihsd_scores = load_vihsd_scores()
    models_ordered = order_models(list(run_preds.keys()))

    main_rows = []
    by_func_dfs = []
    flip_dfs = []

    for base in models_ordered:
        runs = run_preds[base]
        seed_mains = []
        seed_funcs = []
        seed_flips = []
        for _, pred_df in sorted(runs.items()):
            m_metrics, f_df, fl_df, _ = evaluate_single_run(suite_df, pred_df, same_pairs_df, f6_pairs_df)
            seed_mains.append(m_metrics)
            seed_funcs.append(f_df)
            seed_flips.append(fl_df)

        n_seeds = len(runs)
        ddof = 1 if n_seeds > 1 else 0
        vs = vihsd_scores.get(base, {})
        main_rec = {
            "model": base,
            "n_seeds": n_seeds,
            "n_vihsd_runs": vs.get("n_vihsd_runs", 0),
            "vihsd_macro_f1": vs.get("macro_f1", np.nan),
            "vihsd_macro_f1_std": vs.get("macro_f1_std", np.nan),
            "f1_clean": vs.get("f1_clean", np.nan),
            "f1_offensive": vs.get("f1_offensive", np.nan),
            "f1_hate": vs.get("f1_hate", np.nan),
        }
        for k in seed_mains[0].keys():
            vals = np.array([sm[k] for sm in seed_mains], dtype=float)
            main_rec[k] = float(vals.mean())
            main_rec[f"{k}_std"] = float(vals.std(ddof=ddof)) if n_seeds > 1 else 0.0
        main_rows.append(main_rec)

        agg_func = aggregate_numeric(
            seed_funcs,
            key_cols=["group", "n", "n_vihsd_eval"],
            val_cols=["acc_vihsd", "acc_intent_strict", "acc_intent_broad", "pct_clean", "pct_offensive", "pct_hate"],
        )
        agg_func.insert(0, "model", base)
        by_func_dfs.append(agg_func)

        agg_flip = aggregate_numeric(
            seed_flips,
            key_cols=["group", "n_pairs"],
            val_cols=[
                "flip_intent_strict",
                "flip_intent_broad",
                "flip_vihsd",
                "f4_hate_f5a_drop",
                "f4_broad_f5a_drop",
                "f6_correct_strict",
                "f6_correct_broad",
            ],
        )
        agg_flip.insert(0, "model", base)
        flip_dfs.append(agg_flip)

    main_df = pd.DataFrame(main_rows)
    by_func_df = pd.concat(by_func_dfs, ignore_index=True)
    flip_df = pd.concat(flip_dfs, ignore_index=True)

    RESULTS_DIR.mkdir(exist_ok=True)
    main_df.to_csv(RESULTS_DIR / "summary_main.csv", index=False, encoding="utf-8-sig")
    by_func_df.to_csv(RESULTS_DIR / "summary_by_func.csv", index=False, encoding="utf-8-sig")
    flip_df.to_csv(RESULTS_DIR / "summary_flip_by_group.csv", index=False, encoding="utf-8-sig")

    write_latex_tables(main_df, flip_df)
    plot_heatmaps(by_func_df, models_ordered)
    export_error_examples(suite_df, run_preds, models_ordered)

    print("=== TONG HOP CHINH (%) ===")
    disp = main_df[["model", "n_seeds", "vihsd_macro_f1", "acc_vihsd", "acc_intent_strict", "acc_intent_broad", "flip_intent_strict", "flip_intent_broad", "f6_correct_pair_rate"]].copy()
    for c in ["vihsd_macro_f1", "acc_vihsd", "acc_intent_strict", "acc_intent_broad", "flip_intent_strict", "flip_intent_broad", "f6_correct_pair_rate"]:
        disp[c] = (disp[c] * 100).round(1)
    print(disp.to_string(index=False))

    print("\n=== DO CHINH XAC THEO NHOM — INTENT STRICT (% HATE -> CONG_KICH) ===")
    piv_s = (by_func_df.pivot(index="group", columns="model", values="acc_intent_strict").loc[HEATMAP_GROUPS, models_ordered] * 100).round(1)
    print(piv_s.to_string())

    print("\n=== DO CHINH XAC THEO NHOM — INTENT BROAD (% OFF+HATE -> CONG_KICH) ===")
    piv_b = (by_func_df.pivot(index="group", columns="model", values="acc_intent_broad").loc[HEATMAP_GROUPS, models_ordered] * 100).round(1)
    print(piv_b.to_string())

    print("\n=== TI LE LAT NHAN PHAN THUC (%) ===")
    piv_fl = (flip_df.pivot(index="group", columns="model", values="flip_intent_strict").loc[["F1_tuc_vo_hai", "F2_tu_chui", "F3_chui_do_vat", "F4_F5a", "F7_can_ngan", "ALL_SAME_INTENT"], models_ordered] * 100).round(1)
    print(piv_fl.to_string())
    print("\nDa xuat bao cao sang results/, report/tables/ va report/figures/.")


if __name__ == "__main__":
    main()
