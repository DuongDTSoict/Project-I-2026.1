"""Upload results_6ep/ lên một dataset PRIVATE trên Hugging Face, kiểm tra lại, rồi tự hủy máy vast.ai.
Upload lỗi hoặc kiểm tra không khớp -> KHÔNG hủy máy (in cảnh báo và thoát)."""
import os, subprocess, sys
from huggingface_hub import HfApi

api = HfApi(token=os.environ["HF_TOKEN"])
user = api.whoami()["name"]
repo = f"{user}/hsd-project-i-results-6ep"
local = [f for f in os.listdir("results_6ep") if os.path.isfile(os.path.join("results_6ep", f))]
try:
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(repo_id=repo, repo_type="dataset", folder_path="results_6ep", commit_message="results 6 epoch")
    remote = set(api.list_repo_files(repo, repo_type="dataset"))
    missing = [f for f in local if f not in remote]
    if missing:
        raise RuntimeError(f"thiếu trên HF: {missing}")
except Exception as e:
    print("UPLOAD LỖI -> KHÔNG hủy máy. Hãy tự tải bundle/results_6ep.zip rồi Destroy.", e)
    sys.exit(1)
print(f"Đã upload {len(local)} file lên https://huggingface.co/datasets/{repo}")

cid, key = os.environ.get("CONTAINER_ID"), os.environ.get("CONTAINER_API_KEY")
if not cid or not key:
    print("Không thấy CONTAINER_ID/CONTAINER_API_KEY -> không tự hủy được, hãy Destroy tay."); sys.exit(1)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vastai"], check=False)
for action in (["destroy", "instance"], ["stop", "instance"]):   # destroy trước; nếu không được thì ít nhất stop GPU
    r = subprocess.run(["vastai", *action, cid, "--api-key", key], capture_output=True, text=True, input="y\n")  # destroy hỏi y/N
    print(" ".join(action), r.returncode, r.stdout, r.stderr)
    if r.returncode == 0:
        break
