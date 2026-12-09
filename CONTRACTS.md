# CONTRACTS.md: Hợp đồng chung của team

Mọi module phải tuân theo file này để 3 người làm song song mà vẫn ghép được.
**Muốn đổi hợp đồng → báo cả team, cập nhật file này trước, rồi mới sửa code.**

---

## 1. Bản ghi dữ liệu (record)
Mọi tập dữ liệu (golden, tự sinh, public) đều quy về **một định dạng**: `data/<nguồn>/<tên>.jsonl` + ảnh nằm cạnh.

```json
{"sample_id": "synth_hoadon_000123_p2",
 "task": "part2_schema_induction",
 "image": "images/synth_hoadon_000123.png",
 "schema_json": null,
 "ground_truth_json": "{\"document_title\": \"HÓA ĐƠN BÁN LẺ\", ...}",
 "domain": "sieu_thi_hoa_don",
 "difficulty": "easy",
 "source": "synth_v1"}
```

| Trường | Kiểu | Quy định |
|---|---|---|
| `sample_id` | str | Duy nhất toàn repo. Hậu tố `_p1` / `_p2` theo task |
| `task` | str | Đúng một trong: `part1_schema_guided`, `part2_schema_induction` (giống golden samples) |
| `image` | str | Đường dẫn **tương đối so với file .jsonl** |
| `schema_json` | str \| null | Chuỗi JSON schema cho Phần 1; `null` ở Phần 2 |
| `ground_truth_json` | str | Chuỗi JSON đáp án, **dạng gọn** (`json.dumps(obj, ensure_ascii=False)`, không thụt lề) |
| `domain` | str | Chủ đề (1 trong 30 chủ đề), dạng `normalize_key` |
| `difficulty` | str | `easy` / `medium` / `hard` / `negative` (ảnh trắng/mờ) |
| `source` | str | `golden`, `synth_vN`, `mcocr`, ... để lọc/thống kê |

Một ảnh có thể sinh **2 record** (p1 và p2) dùng chung file ảnh.
Trường phụ được phép (module khác có thể bỏ qua): `split`, `group_id`, `template_variant`, `difficulty_raw`, `aug` (xem DECISIONS.md D-010, D-013).
Nhãn Phần 2 phải đúng guideline gán nhãn trong `research/` (Long phụ trách).

## 2. Tách tập
`data/splits/{train,val}.jsonl`: cùng định dạng mục 1.
- `val` cố định, **không bao giờ dùng để train**, gồm golden samples + mẫu tự gán nhãn tay.
- Muốn đổi `val` → ghi vào EXPERIMENTS.md vì điểm cũ không còn so sánh được.

## 3. Prompt
- `prompts/system.txt`: **MỘT** system prompt dùng chung cho cả 2 phần, là thứ dán vào ô "System prompt" trên form nộp bài.
- `prompts/user_part1.txt` (có `{schema}`), `prompts/user_part2.txt`: user prompt.
  ⚠️ **GIẢ ĐỊNH**: lấy từ notebook BTC, chờ BTC xác nhận user prompt thật khi chấm.
- Train và infer **bắt buộc đọc từ chính các file này**, không hard-code prompt trong code.
- Ghép prompt + xử lý ảnh: dùng chung `src/prompting.py` (`build_messages`, `load_image`) cho cả train lẫn infer.
- Đổi prompt = thí nghiệm mới → ghi EXPERIMENTS.md.

## 4. Đầu ra suy luận (predictions)
`outputs/preds/<run_id>.jsonl`, mỗi dòng:
```json
{"sample_id": "...", "task": "...", "raw": "<chuỗi model sinh ra>", "pred": {...}, "valid_json": true, "latency_s": 1.23}
```
- `pred`, `valid_json`: lấy từ `parse_model_output()` trong `src/eval/scorer.py`.
- Suy luận để chấm **phải chạy bằng vLLM**, mô phỏng đúng form nộp bài: system prompt + temperature + top_p + max_tokens.

## 5. Chấm điểm
- `src/eval/scorer.py` = copy **nguyên văn** từ notebook BTC. **Không ai được sửa.**
- Điểm báo cáo luôn gồm: `score_p1`, `score_p2`, `final_score`, tỉ lệ `valid_json`, thời gian trung bình/ảnh.
- Kết quả: `outputs/scores/<run_id>.json`.

## 6. Model nộp bài
- Nộp **model đã merge** lên HF Hub (repo public) — theo thể lệ + form + trả lời BTC (xem `research/02_submission_format.md`).
- Merge vào base **16-bit**. Mọi checkpoint nộp phải qua `src/submit/check_submission` (tham số ≤ 2.5B, đủ file, chat template không bật thinking, vLLM load được).

## 7. Đặt tên
- `run_id` = `YYMMDD-HHMM_<model>_<mô-tả-ngắn>`, vd. `261209-0130_qwen3vl2b_zeroshot`.
- Thư mục: `outputs/checkpoints/<run_id>/`, `outputs/merged/<run_id>/`, `outputs/preds/<run_id>.jsonl`, `outputs/scores/<run_id>.json`.

## 8. Giao diện CLI của từng module
Mỗi module chỉ giao tiếp qua file theo các mục trên. Chữ ký CLI dự kiến:

| Module | Lệnh | Vào → Ra | Phụ trách |
|---|---|---|---|
| `src/data` | `python -m src.data.<tên> --out data/<nguồn>/` | → records (mục 1) | Quý |
| `src/train` | `python -m src.train.sft --config configs/<run>.yaml` | train.jsonl + prompts → `outputs/checkpoints/<run_id>/` | Quý |
| `src/train` | `python -m src.train.merge --adapter ... --out outputs/merged/<run_id>` | adapter → model 16-bit | Quý |
| `src/infer` | `python -m src.infer.vllm_infer --model <path\|hf_id> --data data/splits/val.jsonl --temperature 0 --top_p 1 --max_tokens 1024 --out outputs/preds/<run_id>.jsonl` | → predictions (mục 4) | Thọ |
| `src/data` | `python -m src.data.probes --out data/probes --n 4` | → records chẩn đoán, `source = probe_<tên>` (không dùng để train) | Quý |
| `src/eval` | `python -m src.eval.probe_report --pred ... --data data/probes/records.jsonl` | → bảng Δ theo probe | Quý |
| `src/eval` | `python -m src.eval.score --pred ... --data ... --out outputs/scores/<run_id>.json` | → điểm (mục 5) | Thọ |
| `src/submit` | `python -m src.submit.check_submission <path\|hf_id>` | → PASS/FAIL từng mục | Thọ |
| `tests/` | `pytest tests/` | | Thọ |
| `research/` | file `NN_chu_de.md` | | Long |

## Nhật ký thay đổi hợp đồng
- 09/12/2026: khởi tạo.
- 09/12/2026: thêm trường phụ record (mục 1) và module dùng chung `src/prompting.py` (mục 3).
- 09/12/2026 tối: thêm trường phụ `aug` (list biến đổi đã áp: `occlude`, `photo`, `lowres`, `hand`); bản ghi P1 cho ảnh negative (mọi trường null, bảng `[]`); module probe (D-013).
