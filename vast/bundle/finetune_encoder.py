"""
Mô hình 3 & 4 — Fine-tune encoder (PhoBERT, BamiBERT) trên ViHSD với CÙNG cấu hình.
Dùng trong notebooks/colab_finetune_encoders.ipynb (cần GPU), cũng import được để chạy thử.

  PhoBERT : vinai/phobert-base-v2 — cần tách từ (underthesea), repo gated: cần HF token.
  BamiBERT: Qualcomm-AI-Research/BamiBERT — chạy trên text thô (byte-level BPE).

Cấu hình chung: max_len 256, batch 32, lr 2e-5, 4 epoch, warmup 10%, weight decay 0.01,
cross-entropy không trọng số, chọn epoch tốt nhất theo macro-F1 trên dev, 3 seed.
"""
import copy
import csv
import json
import os
import random
import time

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          PreTrainedTokenizerFast, get_linear_schedule_with_warmup)

ID2LABEL = {0: "CLEAN", 1: "OFFENSIVE", 2: "HATE"}
MODELS = {
    "phobert": dict(hf_id="vinai/phobert-base-v2", segment=True),
    "bamibert": dict(hf_id="Qualcomm-AI-Research/BamiBERT", segment=False),
}
CFG = dict(max_len=256, batch=32, lr=2e-5, epochs=4, warmup=0.1, weight_decay=0.01)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_tokenizer(hf_id):
    try:
        return AutoTokenizer.from_pretrained(hf_id)
    except Exception:
        # BamiBERT: tokenizer_config khai báo XLMRobertaTokenizer nhưng tokenizer.json là BPE,
        # một số bản transformers không nạp được -> nạp thẳng tokenizer.json.
        from huggingface_hub import hf_hub_download
        sm = json.load(open(hf_hub_download(hf_id, "special_tokens_map.json")))
        sm = {k: (v["content"] if isinstance(v, dict) else v) for k, v in sm.items()}
        return PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(hf_id, "tokenizer.json"), **sm)


_seg_cache = {}


def segment(texts):
    """Tách từ cho PhoBERT (underthesea). Có cache vì chậm."""
    from underthesea import word_tokenize
    out = []
    for t in texts:
        if t not in _seg_cache:
            _seg_cache[t] = word_tokenize(t, format="text")
        out.append(_seg_cache[t])
    return out


class Encoded(torch.utils.data.Dataset):
    def __init__(self, enc, labels=None):
        self.enc, self.labels = enc, labels

    def __len__(self):
        return len(self.enc["input_ids"])

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        if self.labels is not None:
            item["labels"] = self.labels[i]
        return item


def make_loader(tok, texts, labels, shuffle, batch):
    enc = tok(texts, truncation=True, max_length=CFG["max_len"])
    enc = {k: enc[k] for k in ["input_ids", "attention_mask"]}

    def collate(items):
        b = tok.pad([{k: it[k] for k in ["input_ids", "attention_mask"]} for it in items], return_tensors="pt")
        if "labels" in items[0]:
            b["labels"] = torch.tensor([it["labels"] for it in items])
        return b
    return DataLoader(Encoded(enc, labels), batch_size=batch, shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def predict_proba(model, loader, dev):
    model.eval()
    out = []
    for b in loader:
        b = {k: v.to(dev) for k, v in b.items() if k != "labels"}
        with torch.autocast(device_type=dev.split(":")[0], enabled=dev.startswith("cuda")):
            logits = model(**b).logits
        out.append(torch.softmax(logits.float(), -1).cpu().numpy())
    return np.concatenate(out)


def run(model_key, seed, data, suite_rows, out_dir, limit=None, hf_id=None, epochs=None):
    """data: dict split -> (texts, labels). Trả về dict điểm số; ghi dự đoán vào out_dir."""
    spec = MODELS[model_key]
    hf_id = hf_id or spec["hf_id"]
    epochs = epochs or CFG["epochs"]
    set_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer(hf_id)
    prep = segment if spec["segment"] else (lambda xs: xs)

    def split(name):
        x, y = data[name]
        return (prep(x[:limit]), y[:limit]) if limit else (prep(x), y)

    (xtr, ytr), (xdv, ydv), (xte, yte) = split("train"), split("dev"), split("test")
    xsu = prep([r["text"] for r in suite_rows])

    model = AutoModelForSequenceClassification.from_pretrained(
        hf_id, num_labels=3, id2label=ID2LABEL, label2id={v: k for k, v in ID2LABEL.items()}).to(dev)
    tr = make_loader(tok, xtr, ytr, True, CFG["batch"])
    dv = make_loader(tok, xdv, None, False, 64)
    te = make_loader(tok, xte, None, False, 64)
    su = make_loader(tok, xsu, None, False, 64)

    no_decay = ["bias", "LayerNorm.weight", "layer_norm"]
    params = [{"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
               "weight_decay": CFG["weight_decay"]},
              {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
               "weight_decay": 0.0}]
    opt = torch.optim.AdamW(params, lr=CFG["lr"])
    total = len(tr) * epochs
    sched = get_linear_schedule_with_warmup(opt, int(CFG["warmup"] * total), total)
    scaler = torch.amp.GradScaler(enabled=dev.startswith("cuda"))

    best, t0 = (-1, None, -1), time.time()
    for ep in range(epochs):
        model.train()
        for b in tr:
            b = {k: v.to(dev) for k, v in b.items()}
            with torch.autocast(device_type=dev.split(":")[0], enabled=dev.startswith("cuda")):
                loss = model(**b).loss
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
        f = f1_score(ydv, predict_proba(model, dv, dev).argmax(1), average="macro")
        print(f"[{model_key} s{seed}] epoch {ep + 1}: dev macro-F1 = {f:.4f} ({time.time() - t0:.0f}s)")
        if f > best[0]:
            best = (f, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep + 1)

    model.load_state_dict(best[1])
    pte = predict_proba(model, te, dev).argmax(1)
    mf1 = f1_score(yte, pte, average="macro")
    pc = f1_score(yte, pte, average=None, labels=[0, 1, 2])
    psu = predict_proba(model, su, dev)

    name = f"{model_key}_s{seed}"
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"preds_{name}.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "text", "pred_vihsd", "pred_intent", "p_clean", "p_offensive", "p_hate"])
        for r, p in zip(suite_rows, psu):
            lab = ID2LABEL[int(p.argmax())]
            w.writerow([r["id"], r["text"], lab, "CONG_KICH" if lab == "HATE" else "KHONG",
                        f"{p[0]:.4f}", f"{p[1]:.4f}", f"{p[2]:.4f}"])
    score = dict(model=name, macro_f1=f"{mf1:.4f}", f1_clean=f"{pc[0]:.4f}", f1_offensive=f"{pc[1]:.4f}",
                 f1_hate=f"{pc[2]:.4f}", note=f"best epoch {best[2]}, dev F1 {best[0]:.4f}, {hf_id}")
    path = os.path.join(out_dir, "vihsd_scores.csv")
    rows = read_csv(path) if os.path.exists(path) else []
    rows = [r for r in rows if r["model"] != name] + [score]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(score.keys()))
        w.writeheader(); w.writerows(rows)
    print(f"[{name}] ViHSD test macro-F1 = {mf1:.4f}  per-class = {np.round(pc, 4)}")
    del model; torch.cuda.empty_cache()
    return score
