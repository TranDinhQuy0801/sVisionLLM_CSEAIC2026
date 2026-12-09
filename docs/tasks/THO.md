# Phiếu công việc: Thọ (Đo lường · Kiểm thử · Cổng nộp bài)

> **Vai trò:** Thọ sở hữu **thước đo** của cả đội. Mọi quyết định "model nào tốt hơn", "có được nộp không" đều dựa trên công cụ Thọ viết.
> Nếu thước đo sai, cả đội tối ưu sai hướng → đây là phần phải **đúng trước, nhanh sau**.
>
> **Đọc trước:** `CONTRACTS.md` (mục 3, 4, 5, 6, 8) · `docs/baseline/pipeline/05.4_INFERENCE_POSTPROCESSING.md` · `docs/baseline/pipeline/05.5_EVALUATION.md` · `DECISIONS.md` · slide 13 trong `context/slides/`.

---

## 0. Bối cảnh cần biết (09/12/2026)

| Mục | Hiện trạng |
|---|---|
| Hạn | Vòng 1 kết thúc **11/12**. Vòng 2 (12/12) dùng **model nộp CUỐI CÙNG** ở Vòng 1, không phải model điểm cao nhất. |
| Nộp bài | Model **đã merge** đẩy lên HF Hub (public) + 1 ô system prompt + temperature/top_p/max tokens. Tối đa 10 lượt. 0 điểm nếu output không phải đúng 1 object JSON. |
| Base model | `Qwen/Qwen3-VL-2B-Instruct` (2.13B). |
| Đã có sẵn | `src/eval/scorer.py` (BTC, **không sửa**), `src/prompting.py` (ghép prompt + ảnh, dùng chung train/infer), `src/data/*` (sinh dữ liệu + QC), `src/train/sft.py`, `src/train/merge.py`. |
| Dữ liệu | `data/splits/val.jsonl` (synthetic, bố cục 4 riêng cho val) + `data/golden/golden.jsonl` (6 mẫu BTC). Định dạng: CONTRACTS mục 1; có thêm trường phụ `split`, `group_id`, `template_variant`. |
| Đầu ra merge | `outputs/merged/<run_id>/` đã khóa `preprocessor_config.json` (256..1024 visual tokens), tắt thinking, generation config greedy. |

Môi trường: tạo **venv riêng cho vLLM** (`uv venv .venv-vllm && uv pip install vllm rapidfuzz scipy pillow pytest`), KHÔNG cài chung với Unsloth (xung đột torch).

---

## 1. Danh sách việc theo thứ tự ưu tiên

| # | Việc | File | Cần GPU? | Hạn | Ai chờ việc này |
|---|---|---|---|---|---|
| **T1** | Suy luận vLLM mô phỏng máy chấm | `src/infer/vllm_infer.py` | Có | **09/12 tối** | Quý (chấm Run 0b, Run 1) |
| **T2** | Wrapper chấm điểm + phân loại lỗi E1–E7 | `src/eval/score.py` | Không | **09/12 tối** | Cả đội |
| **T3** | Cổng kiểm tra trước khi nộp (8 chốt) | `src/submit/check_submission.py` | Chốt 6–7 cần | **10/12 sáng** | Quý (trước lượt nộp #1) |
| **T4** | Bộ kiểm thử | `tests/` | Không | Liên tục, xong khung 10/12 | Cả đội |
| **T5** | Chạy mốc zero-shot Run 0a/0b | (dùng T1+T2) | Có | 10/12 sáng | So sánh với Run 1 |
| **T6** | Ablation theo slide 13 | `configs/*.yaml` + EXPERIMENTS.md | Có | 10/12 → 11/12 | Chọn model nộp cuối |

> Nguyên tắc: T1 + T2 xong trước khi Quý train xong Run 1, để có thể chấm ngay.

---

## T1 · `src/infer/vllm_infer.py`

**Mục tiêu:** chạy model y như máy chấm của BTC → `outputs/preds/<run_id>.jsonl`.

**CLI (CONTRACTS mục 8):**
```bash
python -m src.infer.vllm_infer --model outputs/merged/<run_id>   # hoặc HF id, vd Qwen/Qwen3-VL-2B-Instruct
  --data data/splits/val.jsonl [--data data/golden/golden.jsonl]
  --system prompts/system.txt --temperature 0 --top_p 1 --max_tokens 2048
  --out outputs/preds/<run_id>.jsonl [--limit N]
```

**Yêu cầu bắt buộc:**
1. **Prompt:** dùng `src.prompting.load_prompts()` + `user_text()` (hoặc `build_messages()`), KHÔNG tự viết lại prompt. Cho phép `--system` trỏ file khác để thử system prompt mới (kịch bản 3 phút Vòng 2).
2. **Ảnh:** chỉ `ImageOps.exif_transpose` + `convert("RGB")`, **không tự co ảnh**: để processor của model (đọc `preprocessor_config.json` đã khóa) tự xử lý, giống máy chấm. Đây chính là cách kiểm chứng D-008 trong DECISIONS.md.
3. **vLLM:** `LLM(model=..., limit_mm_per_prompt={"image": 1}, max_model_len=4096, dtype="auto")`, KHÔNG bật LoRA. `SamplingParams(temperature, top_p, max_tokens)`. Gửi ảnh vào `llm.chat()` theo định dạng message mà phiên bản vLLM đang dùng hỗ trợ (`image_pil` hoặc `image_url` dạng data URI base64): viết 1 hàm chuyển đổi nhỏ từ message của `build_messages`.
4. **Chạy theo lô** (truyền cả danh sách vào `llm.chat`), ghi lại tổng thời gian và thời gian/ảnh.
5. **Đầu ra mỗi dòng (CONTRACTS mục 4 + bổ sung):**
   ```json
   {"sample_id": "...", "task": "...", "raw": "...", "pred": {...}, "valid_json": true,
    "pure_json": true, "finish_reason": "stop", "n_output_tokens": 187, "latency_s": 0.41}
   ```
   - `pred`, `valid_json` lấy từ `parse_model_output()` của `scorer.py`.
   - `pure_json` = `json.loads(raw.strip())` thành công và là dict, **không cần cắt gọt** (bảo hiểm khi server BTC parse khắt khe hơn).
   - `finish_reason == "length"` ⇒ bị cắt ở max_tokens (lỗi E1).
6. Ghi kèm `outputs/preds/<run_id>.meta.json`: model, sampling params, md5 của `prompts/system.txt`, md5 của file data, phiên bản vLLM, tổng thời gian.

**Nghiệm thu T1:**
- [ ] Chạy được `Qwen/Qwen3-VL-2B-Instruct` gốc trên 6 golden + 50 mẫu val.
- [ ] Số token ảnh thực tế (log `prompt_token_ids` hoặc đếm) nằm trong 256..1024 với model đã merge → xác nhận vLLM đọc đúng preprocessor đã khóa. **Báo ngay cho Quý nếu không đúng.**
- [ ] Cùng input chạy 2 lần cho cùng output (greedy).

---

## T2 · `src/eval/score.py`

**CLI:**
```bash
python -m src.eval.score --pred outputs/preds/<run_id>.jsonl --data data/splits/val.jsonl --out outputs/scores/<run_id>.json
```

**Yêu cầu:**
1. Gọi **đúng** `score_part1_sample`, `score_part2_sample`, `evaluate_predictions` của `scorer.py`. Mẫu thiếu dự đoán = output rỗng (`{}`) → bị chấm như máy chấm.
2. `outputs/scores/<run_id>.json` gồm (theo 05.5 §5):
   - `official_metrics`: `num_samples, score_p1, score_p2, score_p2_f1_schema, score_p2_f1_pair, final_score`
   - `operational_metrics`: `valid_json_rate, pure_json_rate, truncation_rate, avg_latency_s, p95_latency_s, projected_seconds_50, projected_seconds_100`
   - `breakdown_by_difficulty`, `breakdown_by_domain`, `breakdown_by_source` (golden tách riêng!)
   - `error_taxonomy_counts` E1..E7 (định nghĩa ở 05.5 §3) + `worst_samples`: 20 `sample_id` điểm thấp nhất kèm GT/pred.
3. In bảng tóm tắt ra màn hình và một dòng sẵn để dán vào `EXPERIMENTS.md`.
4. Tùy chọn (rất có ích khi phân tích lỗi): `--html` xuất `outputs/scores/<run_id>_errors.html` hiển thị ảnh + GT + pred tô màu chỗ khác nhau cho 20 mẫu tệ nhất.
5. Tùy chọn: `--compare outputs/scores/A.json`: paired bootstrap (1.000 lần) để biết chênh lệch giữa 2 run có thật hay do nhiễu.

**Phân loại lỗi E1–E7 (tóm tắt, chi tiết ở 05.5 §3):**
| Mã | Phát hiện tự động |
|---|---|
| E1 | `valid_json == False` hoặc `pure_json == False` hoặc `finish_reason == "length"` |
| E2 | GT null mà pred khác null (bịa), hoặc ảnh negative (`gt == {}`) mà pred ≠ `{}` |
| E3 | P2: key_path của pred không có trong GT (sai normalize_key, gộp nhầm header_info, lọt số trang/watermark, không lồng ben_a/ben_b) |
| E4 | Đúng key_path, Levenshtein 1–2, chuỗi < 10 ký tự, `values_match == False` |
| E5 | P1: giá trị pred của key A trùng GT của key B khác trên cùng mẫu (nhầm vai trò) |
| E6 | Lỗi nằm trong trường List[Dict] (thiếu/thừa dòng, sai key cột) |
| E7 | `is_total_valid` ngược GT |

**Nghiệm thu T2:**
- [ ] `final_score` của `score.py` trùng `evaluate_predictions()` tới 1e-10 (test).
- [ ] Chấm GT với chính nó trên val: P1 = 1.0, P2 ≈ 0.99 (trần do scorer bất đối xứng với null, đúng như 00_PROBLEM_ANALYSIS). Nếu khác → báo ngay.

---

## T3 · `src/submit/check_submission.py`

```bash
python -m src.submit.check_submission outputs/merged/<run_id> [--golden data/golden/golden.jsonl] [--skip-vllm]
```
In `PASS / WARN / FAIL` từng chốt, exit code ≠ 0 nếu có FAIL. **8 chốt theo 05.4 §3.4:**
1. Đủ file: `config.json`, `preprocessor_config.json`, `tokenizer.json`, `tokenizer_config.json`, `generation_config.json`, chat template, `*.safetensors`; **không** có `adapter_config.json` hay `quantization_config` (bitsandbytes).
2. Tổng tham số ≤ 2.5B (đọc header safetensors; có thể tái dùng `count_params` trong `src/train/merge.py`).
3. Dtype bf16/fp16.
4. `apply_chat_template(..., add_generation_prompt=True)` kết thúc bằng `<|im_start|>assistant\n`, không chứa `<think>`.
5. `preprocessor_config.json` đã khóa trần pixel (không phải mặc định ~16.7M).
6. vLLM nạp được (không LoRA) + 6/6 golden `pure_json == True` + ảnh trắng 512×512 ở P2 trả `{}`.
7. Ước tính thời gian 50 và 100 ảnh: WARN nếu > 120 s, FAIL nếu > 150 s.
8. In md5 + nội dung `prompts/system.txt` để copy đúng vào form.

---

## T4 · `tests/` (pytest, không cần GPU)

| File | Kiểm gì |
|---|---|
| `tests/test_scorer_wrapper.py` | `score.py` trùng `evaluate_predictions`; mẫu thiếu dự đoán; trần GT-vs-GT |
| `tests/test_parse.py` | `parse_model_output` + `pure_json` với: JSON cụt ngoặc, bọc ```json, có `<think>`, chữ thừa trước/sau, 2 object liền nhau, mảng thay vì object |
| `tests/test_error_taxonomy.py` | Mỗi mã E1–E7 có ít nhất 1 ca dựng tay phát hiện đúng |
| `tests/test_check_submission.py` | Repo giả (safetensors giả như cách test trong `merge.py`): 2.6B tham số → FAIL; còn `adapter_config.json` → FAIL; template có `<think>` → FAIL |
| `tests/test_data_contract.py` | Build 1 chủ đề × 3 ảnh vào thư mục tạm (`python -m src.data.build --domains bien_nhan_dat_coc --n-train 2 --n-val 1`) → `src.data.qc` PASS; mọi key P2 thỏa `normalize_key(k) == k`; `split.py` không rò rỉ group |
| `tests/test_prompt_parity.py` | Message lúc train (`build_messages(with_answer=True)` bỏ assistant) giống hệt message lúc infer; `user_part1.txt` chứa `{schema}`; system prompt đọc từ file |
| `tests/test_compile.py` | Dựng `Doc` tay → `compile_p2` đúng 6 luật (Bên A/B lồng, bảng List[Dict], ô trống null, MST ở đầu trang thành key riêng); `compile_p1` có distractor null và GT khớp schema |

Mục tiêu: `pytest tests/ -q` chạy < 60 s trên laptop.

---

## T5 · Mốc zero-shot (Run 0a / 0b)
- Run 0a: `Qwen/Qwen2-VL-2B-Instruct`, Run 0b: `Qwen/Qwen3-VL-2B-Instruct`, cùng `prompts/system.txt`, cùng val + golden, `max_tokens 2048`.
- Ghi 2 dòng vào `EXPERIMENTS.md`. Mục đích: biết SFT (Run 1) thực sự thêm được bao nhiêu và nhóm lỗi nào giảm.

---

## T6 · Ablation theo slide 13 ("Nên đụng, đừng đụng")

Chỉ bắt đầu khi **Run 1 đã có điểm**. Mỗi run đổi **đúng 1 biến** so với Run 1, cùng dữ liệu, cùng val:

| Run | Biến | Giả thuyết (slide 13) | Đọc kết quả ở đâu |
|---|---|---|---|
| 3a | `lora.vision: true` (lr 1e-4) | Đọc sai ký tự/dấu → sửa ở ViT | E4 giảm ≥ 15%? |
| 3b | `pixels.max: 1572864` (1536 tokens) | Chữ nhỏ cần độ phân giải cao | điểm nhóm `hard` + thời gian 100 ảnh |
| 3c | `lora.r: 32, alpha: 64, rslora: true` | Thêm dung lượng học luật | `score_p2_f1_schema` |
| 3d | `lora.attention: true, mlp: false` (và ngược lại) | Phần nào của LLM quan trọng hơn | `final_score` |

Quy tắc chẩn đoán của slide 13: **sai luật / key / null → sửa phía LLM (dữ liệu, LoRA LLM); đọc sai ký tự → mới cân nhắc ViT.** Kết luận ghi vào `EXPERIMENTS.md` + một mục trong `DECISIONS.md`.
Mỗi config mới: copy `configs/run1_qwen3vl2b.yaml` → `configs/run3a_vision.yaml`, chỉ sửa đúng 1 dòng.

---

## Giao tiếp với Quý
- Quý gửi: đường dẫn `outputs/merged/<run_id>`. Thọ trả: file score + kết quả `check_submission` + **khuyến nghị nộp/không nộp** theo Acceptance Gate (05.5 §4.1).
- Phát hiện lỗi dữ liệu (nhãn sai luật, ảnh che mất giá trị): ghi `sample_id` + mô tả vào issue/nhóm chat để Quý sửa generator.
