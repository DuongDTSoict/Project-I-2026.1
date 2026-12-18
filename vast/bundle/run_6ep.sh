#!/usr/bin/env bash
# Dùng: HF_TOKEN=hf_xxx [AUTO_DESTROY=1] bash run_6ep.sh   (AUTO_DESTROY cần token quyền Write)
# Dùng cũ: HF_TOKEN=hf_xxx bash run_6ep.sh     (token cần quyền Read, đã đồng ý điều khoản vinai/phobert-base-v2)
set -euo pipefail
cd "$(dirname "$0")"
if [ -z "${HF_TOKEN:-}" ]; then echo "Thiếu HF_TOKEN (PhoBERT là repo gated)"; exit 1; fi
export HF_TOKEN
nvidia-smi -L
pip install -q "transformers>=4.56" underthesea scikit-learn pandas sentencepiece huggingface_hub
python run_6ep.py 2>&1 | tee train_6ep.log
grep -q "^XONG" train_6ep.log || { echo "Huấn luyện chưa xong -> không hủy máy"; exit 1; }
cp train_6ep.log results_6ep/
python -c "import shutil; shutil.make_archive('results_6ep', 'zip', '.', 'results_6ep')"
echo "Đã đóng gói: $(pwd)/results_6ep.zip"
if [ "${AUTO_DESTROY:-0}" = "1" ]; then python finish_and_destroy.py; else echo "Tải về rồi DESTROY máy để ngừng tính tiền."; fi
