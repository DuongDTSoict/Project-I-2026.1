"""Chạy lại PhoBERT + BamiBERT 6 epoch, 3 seed trên máy thuê. Kết quả -> results_6ep/.
Cấu hình y hệt bản 4 epoch (fp16 AMP, lr 2e-5, batch 32, max_len 256), chỉ đổi số epoch."""
import os, sys, time
BASE = os.path.dirname(os.path.abspath(__file__))          # vast/
ROOT = os.path.dirname(BASE)                                # gốc repo
sys.path.insert(0, os.path.join(ROOT, "models"))
import finetune_encoder as fe

OUT = os.path.join(BASE, "results_6ep")
os.makedirs(OUT, exist_ok=True)
data = {}
for s in ["train", "dev", "test"]:
    rows = fe.read_csv(f"{BASE}/vihsd/{s}.csv")
    data[s] = ([(r["free_text"] or "").strip() for r in rows], [int(r["label_id"]) for r in rows])
suite = fe.read_csv(f"{ROOT}/suite/functional_suite_v1.csv")
done = {r["model"] for r in fe.read_csv(f"{OUT}/vihsd_scores.csv")} if os.path.exists(f"{OUT}/vihsd_scores.csv") else set()
t0 = time.time()
for model_key in ["bamibert", "phobert"]:
    for seed in [42, 43, 44]:
        if f"{model_key}_s{seed}" in done:
            print("bỏ qua (đã có):", model_key, seed); continue
        fe.run(model_key, seed, data, suite, OUT, epochs=6)
        print(f"--- tổng thời gian {time.time() - t0:.0f}s", flush=True)
print("XONG")
