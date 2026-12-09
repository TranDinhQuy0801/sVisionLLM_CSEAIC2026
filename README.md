# sVisionLLM_CSEAIC2026

Hội thi Kỹ thuật AI 2026: Thách thức Mô hình Thị giác nhỏ. Một VLM ≤ 2.5B tham số, nhận ảnh tài liệu tiếng Việt và trả JSON.
- Phần 1 (40%): trích xuất theo schema cho trước.
- Phần 2 (60%): tự dựng schema theo đặc tả của BTC.

**Đọc trước khi code: [`CONTRACTS.md`](CONTRACTS.md).**

## Cấu trúc
```
context/        tài liệu BTC (thể lệ, slide, ảnh)
research/       ghi chú research (Long)
prompts/        system prompt chung + user prompt (nguồn duy nhất cho train & infer)
configs/        config train/infer theo từng run
src/data/       sinh & chuyển đổi dữ liệu → records
src/train/      SFT LoRA + merge
src/infer/      suy luận bằng vLLM, mô phỏng máy chấm
src/eval/       scorer.py chính thức của BTC (không sửa) + wrapper chấm
src/submit/     kiểm tra model trước khi nộp
tests/          kiểm thử (Thọ)
EXPERIMENTS.md  nhật ký thí nghiệm & lượt nộp
data/, outputs/ không commit
```

## Phân công
| Người | Việc |
|---|---|
| Quý | Sinh dữ liệu, train, merge, nộp bài |
| Long | Research + guideline gán nhãn Phần 2 |
| Thọ | Kiểm thử, infer/eval bằng vLLM, check_submission; sau đó ablation theo slide 13 |

## Cài đặt
```bash
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt
```

## Chạy pipeline (data → train → merge)
```bash
# 1. Dữ liệu (chạy trên máy có Chromium: lần đầu `playwright install chromium`)
python -m src.data.golden --out data/golden                        # 6 golden samples (chỉ để val)
python -m src.data.build --out data/synth_v1 --n-train 180 --n-val 15
python -m src.data.split --sources data/synth_v1 --golden data/golden/golden.jsonl --out data/splits
python -m src.data.qc data/splits/train.jsonl data/splits/val.jsonl

# 2. Train (GPU NVIDIA: Colab/Kaggle/server)
python -m src.train.sft --config configs/run1_qwen3vl2b.yaml --check-only   # token & masking
python -m src.train.sft --config configs/run1_qwen3vl2b.yaml --overfit 16   # test 5 phút
python -m src.train.sft --config configs/run1_qwen3vl2b.yaml

# 3. Merge 16-bit → repo nộp bài
python -m src.train.merge --adapter outputs/checkpoints/<run_id>/<checkpoint> --out outputs/merged/<run_id>
huggingface-cli upload <user>/<repo> outputs/merged/<run_id> .   # repo public, chỉ đẩy sau khi qua check_submission
```
Quyết định triển khai: [`DECISIONS.md`](DECISIONS.md).
