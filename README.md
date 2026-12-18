# Project I - 2026.1: Kiểm thử hành vi các mô hình phát hiện ngôn từ thù ghét tiếng Việt

> ⚠️ **Cảnh báo nội dung.** Bộ kiểm thử (`suite/`), các file kết quả (`results*/`) và báo cáo chứa câu có từ ngữ thô tục, xúc phạm hoặc công kích cá nhân/nhóm người. Các câu này được viết ra **chỉ để kiểm thử mô hình** và không phản ánh quan điểm của tác giả. Không dùng để huấn luyện mô hình sinh văn bản hay phát tán.

Đồ án Project I (IT3150), Trường Công nghệ Thông tin và Truyền thông, Đại học Bách khoa Hà Nội.

- Sinh viên: Đặng Thái Dương (202416176), Khoa học máy tính 01 - K69
- GVHD: TS. Phạm Đăng Hải
- Báo cáo: [`report/main.pdf`](report/main.pdf)

## Ý tưởng

Các mô hình phát hiện ngôn từ thù ghét (HSD) tiếng Việt thường được đánh giá bằng macro-F1 trên ViHSD. Đề tài xây dựng một **bộ kiểm thử hành vi** (theo hướng HateCheck) gồm 300 câu, chia thành 9 nhóm chức năng, để xem mô hình nhận ra **ý định công kích** hay chỉ **đếm từ tục**.

- Mỗi câu có hai nhãn kỳ vọng: `expected_intent` (CONG_KICH/KHONG) và `expected_vihsd` (CLEAN/OFFENSIVE/HATE theo quy tắc của ViHSD).
- Các câu được ghép thành cặp phản thực (`pair_id`), chỉ khác nhau một yếu tố như có/không từ tục hoặc có/không phủ định.
- Có thêm một cặp đối chứng trên cùng backbone: Qwen3-4B trước và sau QLoRA trên ViHSD.

## Mô hình

| Mô hình | Ghi chú |
|---|---|
| Từ điển | baseline quy tắc |
| TF-IDF + LR | `models/train_tfidf.py` |
| PhoBERT-base-v2, BamiBERT | fine-tune cùng cấu hình, 3 seed (`models/finetune_encoder.py`) |
| ViHateT5-base-HSD | checkpoint công khai (`models/run_vihatet5.py`) |
| Qwen3-4B | zero-shot, few-shot và QLoRA (`models/qwen_llm.py`) |

## Cấu trúc

```
suite/        bộ kiểm thử v1 + script sinh (build_suite.py) + thống kê token ViHSD
models/       huấn luyện / suy luận từng mô hình
notebooks/    notebook Colab (encoder 4 và 6 epoch, Qwen3-4B)
eval/         evaluate.py (bảng, heatmap, lật nhãn), stats.py (bootstrap CI, McNemar)
results/      dự đoán trên bộ kiểm thử + điểm ViHSD (cấu hình chính, 4 epoch)
results_6ep/  chạy lại PhoBERT/BamiBERT với 6 epoch (kiểm tra độ vững)
vast/         script chạy lại 6 epoch trên máy GPU thuê (vast.ai); chạy từ gốc repo:
              HF_TOKEN=... bash vast/run_6ep_hf.sh
report/       mã nguồn LaTeX và PDF báo cáo
```

## Tái lập

1. **Dữ liệu ViHSD không có trong repo.** Tải từ [uitnlp/vihsd](https://huggingface.co/datasets/uitnlp/vihsd) (cần đồng ý điều khoản) hoặc liên hệ nhóm tác giả. Đặt `train.csv`, `dev.csv`, `test.csv` vào thư mục `vihsd/` cạnh repo, hoặc trỏ biến môi trường `VIHSD_DIR` tới đó.
2. Cài thư viện: `pip install torch transformers peft bitsandbytes scikit-learn pandas underthesea matplotlib`.
3. PhoBERT là mô hình gated, nên cần đặt `HF_TOKEN`.
4. Chạy các mô hình trong `models/` hoặc notebook trong `notebooks/`. Dự đoán được ghi vào `results/preds_*.csv`.
5. Chạy `python eval/evaluate.py` rồi `python eval/stats.py` để sinh bảng và hình vào `report/`.
6. Biên dịch báo cáo: `cd report && latexmk -pdf main.tex`.

## Trích dẫn dữ liệu

Luu, S. T., Nguyen, K. V., & Nguyen, N. L.-T. (2021). *A Large-scale Dataset for Hate Speech Detection on Vietnamese Social Media Texts.* IEA/AIE 2021.
