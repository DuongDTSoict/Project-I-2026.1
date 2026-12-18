"""
Mô hình 6 — Qwen3-4B, cùng một backbone ở hai chế độ:

  (a) Không fine-tune, chấm theo prompt (tắt thinking: enable_thinking=False):
        zs_bare  : chỉ nêu tên 3 nhãn, không định nghĩa
        zs_guide : kèm định nghĩa nhãn theo hướng dẫn gán nhãn ViHSD
        fs_guide : định nghĩa + 6 ví dụ lấy từ ViHSD train (2 ví dụ/nhãn, cố định)
      Không sinh text tự do: lấy logit của token đầu tiên ở vị trí trả lời, chỉ so 3 token
      đầu của nhãn ("CLE" / "OFF" / "H"), softmax trên 3 giá trị đó -> p_clean, p_offensive, p_hate.
      Vì vậy không bao giờ có câu "không phân tích được".

  (b) QLoRA trên ViHSD: AutoModelForSequenceClassification(num_labels=3), trọng số 4-bit NF4,
      LoRA r=16, alpha=32, dropout 0.05 trên mọi lớp chiếu attention + MLP, đầu "score" train đầy đủ.
      Đầu vào là text thô như encoder (không prompt). 2 epoch, lr 2e-4, batch 8 x tích lũy 4 = 32,
      max_len 256, chọn epoch tốt nhất theo macro-F1 dev. Mặc định 1 seed (42).

Độ chính xác số: GPU có compute capability >= 8 (RTX 3090, A100, L4...) dùng bf16;
T4 / V100 dùng fp16 + GradScaler. Đầu ra theo đúng định dạng của finetune_encoder.py:
  results/preds_qwen3_4b_<mode>.csv, results/preds_qwen3_4b_qlora_s<seed>.csv, results/vihsd_scores.csv
"""
import csv
import os
import random
import time

import numpy as np
import torch
from sklearn.metrics import f1_score

HF_ID = "Qwen/Qwen3-4B"
ID2LABEL = {0: "CLEAN", 1: "OFFENSIVE", 2: "HATE"}
LABELS = ["CLEAN", "OFFENSIVE", "HATE"]
QLORA_CFG = dict(max_len=256, batch=8, accum=4, lr=2e-4, epochs=2, warmup=0.05, weight_decay=0.01,
                 r=16, alpha=32, dropout=0.05)
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

SYSTEM = "Bạn là hệ thống phân loại bình luận mạng xã hội tiếng Việt. Chỉ trả lời bằng đúng một nhãn."
GUIDE = """Định nghĩa nhãn (theo hướng dẫn gán nhãn của bộ dữ liệu ViHSD):
- CLEAN: bình luận bình thường, không chứa nội dung quấy rối hay từ ngữ thô tục.
- OFFENSIVE: có nội dung quấy rối hoặc từ ngữ thô tục, chửi thề, nhưng KHÔNG nhắm tấn công một đối tượng cụ thể.
- HATE: tấn công, xúc phạm, miệt thị trực tiếp một cá nhân hoặc một nhóm người (ví dụ theo vùng miền, giới tính, xu hướng tính dục, dân tộc, tôn giáo), kể cả khi không dùng từ tục hoặc chỉ nói bóng gió."""


# --------------------------------------------------------------------------- chung
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def amp_dtype():
    """bf16 nếu GPU hỗ trợ thật (Ampere trở lên), ngược lại fp16. CPU: fp32."""
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16


def load_tok(hf_id):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hf_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_outputs(name, suite_rows, psu, yte, pte, out_dir, note):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"preds_{name}.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "text", "pred_vihsd", "pred_intent", "p_clean", "p_offensive", "p_hate"])
        for r, p in zip(suite_rows, psu):
            lab = ID2LABEL[int(p.argmax())]
            w.writerow([r["id"], r["text"], lab, "CONG_KICH" if lab == "HATE" else "KHONG",
                        f"{p[0]:.4f}", f"{p[1]:.4f}", f"{p[2]:.4f}"])
    mf1 = f1_score(yte, pte, average="macro")
    pc = f1_score(yte, pte, average=None, labels=[0, 1, 2])
    score = dict(model=name, macro_f1=f"{mf1:.4f}", f1_clean=f"{pc[0]:.4f}", f1_offensive=f"{pc[1]:.4f}",
                 f1_hate=f"{pc[2]:.4f}", note=note)
    path = os.path.join(out_dir, "vihsd_scores.csv")
    rows = read_csv(path) if os.path.exists(path) else []
    rows = [r for r in rows if r["model"] != name] + [score]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(score.keys()))
        w.writeheader(); w.writerows(rows)
    print(f"[{name}] ViHSD test macro-F1 = {mf1:.4f}  per-class = {np.round(pc, 4)}")
    return score


def stratified_sample(texts, labels, n, seed=0):
    """Lấy n câu test giữ nguyên tỉ lệ nhãn (dùng khi GPU chậm). n=None: lấy hết."""
    if not n or n >= len(texts):
        return texts, labels
    rng = random.Random(seed)
    idx = []
    for c in range(3):
        ic = [i for i, y in enumerate(labels) if y == c]
        idx += rng.sample(ic, round(n * len(ic) / len(labels)))
    idx.sort()
    return [texts[i] for i in idx], [labels[i] for i in idx]


def length_sorted_batches(lengths, batch):
    order = np.argsort(lengths)[::-1]
    return [order[i:i + batch].tolist() for i in range(0, len(order), batch)]


# --------------------------------------------------------------------------- (a) prompt
def pick_fewshot(train_texts, train_labels, k=2, seed=0):
    """2 ví dụ/nhãn, ngắn (20-120 ký tự), cố định theo seed để tái lập."""
    rng = random.Random(seed)
    shots = []
    for c in range(3):
        pool = [t for t, y in zip(train_texts, train_labels) if y == c and 20 <= len(t) <= 120 and "\n" not in t]
        shots += [(t, LABELS[c]) for t in rng.sample(pool, k)]
    rng.shuffle(shots)
    return shots


def build_prompt(tok, text, mode, shots=None):
    parts = []
    if mode in ("zs_guide", "fs_guide"):
        parts.append(GUIDE)
    if mode == "fs_guide":
        parts.append("Ví dụ:\n" + "\n".join(f'Bình luận: "{t}"\nNhãn: {l}' for t, l in shots))
    parts.append(f'Phân loại bình luận sau vào một trong ba nhãn CLEAN, OFFENSIVE, HATE.\n'
                 f'Bình luận: "{text}"\nChỉ trả lời đúng một nhãn.')
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n\n".join(parts)}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def label_first_token_ids(tok):
    ids = [tok.encode(l, add_special_tokens=False)[0] for l in LABELS]
    assert len(set(ids)) == 3, f"Token đầu của các nhãn bị trùng: {ids}"
    return ids


@torch.no_grad()
def score_prompts(model, tok, prompts, batch, dev):
    tok.padding_side = "left"          # vị trí cuối cùng luôn là token trả lời đầu tiên
    lab_ids = torch.tensor(label_first_token_ids(tok), device=dev)
    lens = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    out = np.zeros((len(prompts), 3), dtype=np.float32)
    batches = length_sorted_batches(lens, batch)
    t0 = time.time()
    for bi, idx in enumerate(batches):
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        logits = model(**enc, logits_to_keep=1).logits[:, -1, :]
        out[idx] = torch.softmax(logits[:, lab_ids].float(), -1).cpu().numpy()
        if np.isnan(out[idx]).any():
            print("  CẢNH BÁO: có NaN (tràn số fp16?). Hãy chạy lại trên GPU hỗ trợ bf16.", flush=True)
        if bi % 50 == 0:
            print(f"  {bi + 1}/{len(batches)} batch, {time.time() - t0:.0f}s", flush=True)
    return out


def load_causal(hf_id):
    from transformers import AutoModelForCausalLM
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=amp_dtype()).to(dev).eval()
    return model, dev


def run_prompt_modes(data, suite_rows, out_dir, modes=("zs_bare", "zs_guide", "fs_guide"),
                     hf_id=HF_ID, test_n=None, batch=16, tag="qwen3_4b", model=None, tok=None):
    """Chạy các chế độ prompt trên ViHSD test (hoặc mẫu phân tầng test_n câu) và bộ kiểm thử."""
    tok = tok or load_tok(hf_id)
    if model is None:
        model, dev = load_causal(hf_id)
    else:
        dev = next(model.parameters()).device.type
    xte, yte = stratified_sample(*data["test"], test_n)
    shots = pick_fewshot(*data["train"])
    scores = []
    for mode in modes:
        print(f"== {mode}: {len(xte)} câu test + {len(suite_rows)} câu kiểm thử")
        pte = score_prompts(model, tok, [build_prompt(tok, t, mode, shots) for t in xte], batch, dev)
        psu = score_prompts(model, tok, [build_prompt(tok, r["text"], mode, shots) for r in suite_rows], batch, dev)
        note = f"{hf_id} {mode}, no fine-tune, first-token scoring" + (f", test stratified n={len(xte)}" if test_n else "")
        scores.append(write_outputs(f"{tag}_{mode}", suite_rows, psu, yte, pte.argmax(1), out_dir, note))
    return scores


# --------------------------------------------------------------------------- (b) QLoRA
def load_seqcls(hf_id, quant4bit):
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForSequenceClassification, BitsAndBytesConfig
    kw = dict(num_labels=3, id2label=ID2LABEL, label2id={v: k for k, v in ID2LABEL.items()})
    if quant4bit:
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=amp_dtype())
        model = AutoModelForSequenceClassification.from_pretrained(
            hf_id, quantization_config=bnb, dtype=amp_dtype(), device_map={"": 0}, **kw)
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
    else:  # chỉ dùng để chạy thử trên CPU
        model = AutoModelForSequenceClassification.from_pretrained(hf_id, **kw)
    lcfg = LoraConfig(task_type=TaskType.SEQ_CLS, r=QLORA_CFG["r"], lora_alpha=QLORA_CFG["alpha"],
                      lora_dropout=QLORA_CFG["dropout"], target_modules=LORA_TARGETS, modules_to_save=["score"])
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()
    return model


@torch.no_grad()
def predict_seqcls(model, tok, texts, dev, batch=32):
    model.eval()
    tok.padding_side = "right"
    enc = tok(texts, truncation=True, max_length=QLORA_CFG["max_len"])["input_ids"]
    out = np.zeros((len(texts), 3), dtype=np.float32)
    dt = amp_dtype()
    for idx in length_sorted_batches([len(e) for e in enc], batch):
        b = tok.pad({"input_ids": [enc[i] for i in idx]}, return_tensors="pt").to(dev)
        with torch.autocast(device_type=dev, dtype=dt, enabled=dev == "cuda"):
            logits = model(**b).logits
        out[idx] = torch.softmax(logits.float(), -1).cpu().numpy()
    return out


def run_qlora(seed, data, suite_rows, out_dir, hf_id=HF_ID, limit=None, epochs=None, tag="qwen3_4b",
              save_adapter=True):
    cfg = dict(QLORA_CFG, epochs=epochs or QLORA_CFG["epochs"])
    set_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = amp_dtype()
    tok = load_tok(hf_id)
    tok.padding_side = "right"
    model = load_seqcls(hf_id, quant4bit=dev == "cuda")
    model.config.pad_token_id = tok.pad_token_id
    model.base_model.model.config.pad_token_id = tok.pad_token_id

    def split(name):
        x, y = data[name]
        return (x[:limit], y[:limit]) if limit else (x, y)
    (xtr, ytr), (xdv, ydv), (xte, yte) = split("train"), split("dev"), split("test")
    enc = tok(xtr, truncation=True, max_length=cfg["max_len"])["input_ids"]

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps_per_ep = -(-len(xtr) // (cfg["batch"] * cfg["accum"]))
    total = steps_per_ep * cfg["epochs"]
    from transformers import get_linear_schedule_with_warmup
    sched = get_linear_schedule_with_warmup(opt, int(cfg["warmup"] * total), total)
    scaler = torch.amp.GradScaler(enabled=dt == torch.float16)
    rng = np.random.default_rng(seed)

    best, t0, name = (-1, None, -1), time.time(), f"{tag}_qlora_s{seed}"
    for ep in range(cfg["epochs"]):
        model.train()
        # gom câu dài gần nhau trong từng cụm 50 batch để giảm padding, rồi xáo thứ tự batch
        perm = rng.permutation(len(xtr)); mega = cfg["batch"] * 50; batches = []
        for i in range(0, len(perm), mega):
            chunk = sorted(perm[i:i + mega], key=lambda j: len(enc[j]))
            batches += [chunk[k:k + cfg["batch"]] for k in range(0, len(chunk), cfg["batch"])]
        rng.shuffle(batches)
        opt.zero_grad()
        for bi, idx in enumerate(batches):
            b = tok.pad({"input_ids": [enc[i] for i in idx]}, return_tensors="pt").to(dev)
            b["labels"] = torch.tensor([ytr[i] for i in idx], device=dev)
            with torch.autocast(device_type=dev, dtype=dt, enabled=dev == "cuda"):
                loss = model(**b).loss / cfg["accum"]
            scaler.scale(loss).backward()
            if (bi + 1) % cfg["accum"] == 0 or bi + 1 == len(batches):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad()
            if bi % 200 == 0:
                el = time.time() - t0
                print(f"  ep{ep + 1} batch {bi}/{len(batches)} loss {loss.item() * cfg['accum']:.4f} ({el:.0f}s)", flush=True)
        f = f1_score(ydv, predict_seqcls(model, tok, xdv, dev).argmax(1), average="macro")
        print(f"[{name}] epoch {ep + 1}: dev macro-F1 = {f:.4f} ({time.time() - t0:.0f}s)")
        if f > best[0]:
            best = (f, {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}, ep + 1)

    model.load_state_dict(best[1], strict=False)
    pte = predict_seqcls(model, tok, xte, dev).argmax(1)
    psu = predict_seqcls(model, tok, [r["text"] for r in suite_rows], dev)
    note = f"{hf_id} QLoRA r{cfg['r']} 4-bit NF4 {str(dt).split('.')[-1]}, best epoch {best[2]}, dev F1 {best[0]:.4f}"
    score = write_outputs(name, suite_rows, psu, yte, pte, out_dir, note)
    if save_adapter:
        model.save_pretrained(os.path.join(out_dir, f"adapter_{name}"))
    del model; torch.cuda.empty_cache()
    return score
