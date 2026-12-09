# Bàn giao T1–T2: Suy luận · Chấm điểm (Thọ)

> **Mục tiêu:** có công cụ chấm Run 0b và Run 1 trên cùng tập val, để Quý so model ngay sau khi merge.
>
> **Trạng thái tại `f24a193`:** T1/T2 đã qua **64 test CPU**. **Chưa nghiệm thu trên vLLM/GPU và val thật.** Kiểm tra trước khi nộp là **T3**, không nằm trong bàn giao này.
>
> **Đọc trước:** [`CONTRACTS.md`](../../CONTRACTS.md) (mục 3, 4, 5, 8) · [`THO.md`](THO.md) (T1, T2) · [`QUY.md`](QUY.md) (Bước 2, Bước 4).

---

## 0. Hiện trạng

| Phần | Đã có | Còn mở |
|---|---|---|
| **T1** · `src/infer/vllm_infer.py` | Chạy theo lô → predictions JSONL + metadata. Dùng prompt chung; ảnh chỉ xoay EXIF và chuyển RGB, **không tự resize**. Đã kiểm luồng với vLLM giả lập. | Chạy Qwen3-VL gốc trên GPU, so hai lượt greedy, đo token ảnh trên model merge (D-008). |
| **T2** · `src/eval/score.py` | Điểm khớp scorer BTC đến `1e-10` trên test. Có chỉ số JSON, E1–E7, tối đa 20 mẫu điểm thấp nhất và một dòng để dán vào `EXPERIMENTS.md`. | Chấm đáp án với chính nó trên bản val đã chốt; sau đó chấm các dự đoán thật. |

**Không sửa `src/eval/scorer.py`.** `valid_json` là cờ của parser BTC; `pure_json` kiểm đầu ra thô có đúng một object JSON hay không. Hai cờ không thay thế nhau.

## 1. Chạy T1 → T2

Chạy từ gốc repo. Dùng **venv riêng cho vLLM**, KHÔNG cài chung với Unsloth. Ví dụ chạy Run 0b trên val:

```bash
RUN_ID=261209-1530_qwen3vl2b_run0b
DATA=data/splits/val.jsonl

python -m src.infer.vllm_infer \
  --model Qwen/Qwen3-VL-2B-Instruct \
  --data "$DATA" --system prompts/system.txt \
  --temperature 0 --top_p 1 --max_tokens 2048 \
  --out "outputs/preds/$RUN_ID.jsonl"

python -m src.eval.score \
  --pred "outputs/preds/$RUN_ID.jsonl" \
  --data "$DATA" \
  --out "outputs/scores/$RUN_ID.json"
```

**Kiểm tra trước khi dùng điểm (đừng bỏ qua):**

1. **Dùng cùng một manifest cho T1 và T2.** Nếu chạy chung **6 Golden + 50 val**, tạo một manifest có **56 ID không trùng**, kiểm đường dẫn ảnh rồi dùng **chính file đó** trong cả hai lệnh. Nếu chạy riêng Golden và val, mỗi tập dùng một `run_id`. Không đưa nhiều `--data` vào một lượt T1 rồi chấm với chỉ một file đáp án.
2. **Xem `reference_manifest.status` trong báo cáo.** MD5 khớp → `verified`. MD5 lệch → T2 dừng. Thiếu digest → `unverified`, chỉ dùng để debug, **không dùng để so model**.
3. **Đọc đúng số thời gian.** Giây/ảnh của T1 là trung bình theo lô, dùng để ước tính thời gian xử lý. Nếu chưa đo từng yêu cầu riêng, `p95_latency_s` để `null`.

## 2. Nghiệm thu

- [ ] **T1 · Chạy thật:** `Qwen/Qwen3-VL-2B-Instruct` gốc chạy đủ **6 Golden + 50 mẫu val không trùng**.
- [ ] **T1 · Token ảnh:** với model **đã merge**, đo số token ảnh thực tế trong khoảng **256..1024**. Ngoài khoảng → báo Quý, không đánh dấu đạt chỉ vì file config có ghi giới hạn.
- [ ] **T1 · Greedy:** chạy hai lần với cùng input, prompt và cấu hình; lưu hai file riêng rồi so `raw` theo `sample_id`.
- [x] **T2 · So với scorer:** `final_score` khớp `evaluate_predictions()` đến `1e-10` trên test CPU.
- [ ] **T2 · Điểm trần val:** chấm đáp án với chính nó trên val đã chốt. Phiếu T2 dự kiến **P1 = 1.0, P2 ≈ 0.99**; nếu khác → báo Quý, không sửa scorer để ép điểm.

## 3. Bàn giao với Quý

| Khi nào | Quý gửi | Thọ trả |
|---|---|---|
| **Khi chốt val** | `data.zip` hoặc link chứa `val.jsonl`, `golden.jsonl` và ảnh đúng cấu trúc thư mục. Kèm MD5 của val; xác nhận Golden đã nằm trong val chưa. Nếu dùng chung GPU, chốt nơi và giờ chạy. | Kết quả nghiệm thu Run 0b và điểm trần trên val. Thọ tự chọn 50 mẫu không trùng Golden. |
| **Khi Run 1 đã merge** | Đường dẫn truy cập được tới `outputs/merged/<run_id>/` (**không phải thư mục adapter**). | Số token ảnh thực đo và báo cáo Run 1 trên cùng tập val để so với Run 0b. |
