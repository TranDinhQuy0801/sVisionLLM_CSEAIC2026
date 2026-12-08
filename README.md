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
