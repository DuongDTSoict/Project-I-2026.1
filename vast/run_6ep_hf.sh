#!/usr/bin/env bash
# Bản chạy trên vast.ai không cần upload dữ liệu: ViHSD tải thẳng từ HF (uitnlp/vihsd, giống hệt bản local).
set -euo pipefail
cd "$(dirname "$0")"
: "${HF_TOKEN:?Thiếu HF_TOKEN}"
export HF_TOKEN
nvidia-smi -L
pip install -q "transformers>=4.56" underthesea scikit-learn pandas sentencepiece huggingface_hub
mkdir -p vihsd
python - <<'PY'
from huggingface_hub import hf_hub_download
import shutil
for s in ["train", "dev", "test"]:
    p = hf_hub_download("uitnlp/vihsd", f"{s}.csv", repo_type="dataset")
    shutil.copy(p, f"vihsd/{s}.csv")
print("ViHSD OK")
PY
sha256sum vihsd/*.csv
python run_6ep.py 2>&1 | tee train_6ep.log
cp train_6ep.log results_6ep/
python -c "import shutil; shutil.make_archive('results_6ep', 'zip', '.', 'results_6ep')"
echo "ALL_DONE"
