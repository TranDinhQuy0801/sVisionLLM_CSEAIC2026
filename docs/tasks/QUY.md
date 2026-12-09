# Hướng dẫn công việc: Quý (Dữ liệu · Train · Merge · Nộp bài)

> **Mục tiêu trước mắt:** có **lượt nộp #1** (Run 1 = Qwen3-VL-2B + synth_v1) sớm nhất có thể, chậm nhất sáng 10/12.
> Sau đó lặp: phân tích lỗi (Thọ) → sửa/thêm dữ liệu → train lại → nộp.
> Quyết định triển khai đã ghi ở `DECISIONS.md`; khi thay đổi gì, ghi thêm vào đó.

---

## Lịch dự kiến

| Thời điểm | Quý | Phụ thuộc |
|---|---|---|
| 09/12 chiều | Bước 1–2: cài môi trường, sinh synth_v1, đưa dữ liệu lên GPU | — |
| 09/12 tối | Bước 3: `--check-only` → `--overfit 16` → train Run 1 | GPU |
| 10/12 sáng | Bước 4–5: merge, Thọ chấm + check_submission, **nộp #1** | T1, T2, T3 của Thọ |
| 10/12 chiều | Bước 6: đọc lỗi → synth_v2 (thêm chủ đề, sửa lỗi) → Run 2 | Báo cáo lỗi của Thọ |
| 11/12 | Ablation tốt nhất + **chốt lượt nộp cuối** (model dùng cho Vòng 2) | |

---

## Bước 1 · Môi trường

**Trên Mac (sinh dữ liệu):**
```bash
cd ~/code/personal/sVisionLLM_CSEAIC2026
uv venv && source .venv/bin/activate
uv pip install jinja2 playwright pillow numpy opencv-python-headless pyyaml datasets rapidfuzz scipy
playwright install chromium
```

**Trên GPU (Colab/Kaggle/server thuê):**
```bash
git clone <repo> && cd sVisionLLM_CSEAIC2026
pip install -U unsloth unsloth_zoo trl peft pyyaml rapidfuzz scipy
```
- T4 16GB → tự chạy QLoRA 4-bit. L4/3090/4090 24GB → LoRA bf16 (khuyến nghị: nhanh gấp đôi, merge không lệch).
- `requirements.txt` gom cả hai, nhưng tách venv: train (Unsloth) và vLLM (Thọ) **không cài chung**.

---

## Bước 2 · Sinh dữ liệu synth_v1

> ⚠️ **ĐÃ CHẠY XONG ngày 09/12 — KHÔNG chạy lại.** Chạy lại sẽ ghi đè val đã chốt (md5 `1d72ac0f…`). Từ 09/12 tối `build.py` và `split.py` tự dừng nếu thư mục đích đã có dữ liệu. Bản gốc nằm trong `data.zip`. Việc mới: xem mục "Run 2" cuối file.

```bash
python -m src.data.golden --out data/golden                    # 6 golden (chỉ dùng cho val, KHÔNG train)
python -m src.data.build --out data/synth_v1 --n-train 190 --n-val 15 --seed 2026
python -m src.data.split --sources data/synth_v1 --golden data/golden/golden.jsonl --out data/splits
python -m src.data.qc data/splits/train.jsonl data/splits/val.jsonl
```
Với 12 chủ đề: ~2.280 ảnh train → ~4.400 bản ghi; ~180 ảnh val → ~350 bản ghi + 6 golden. Mất khoảng 8–10 phút.

**Kiểm tra trước khi train (đừng bỏ qua):**
1. `data/synth_v1/rejected.jsonl` gần như rỗng. Nhiều lỗi → xem lý do, thường do font Mac làm vỡ chữ.
2. Mở 10–20 ảnh ngẫu nhiên trong `data/synth_v1/images/` so với `ground_truth_json`: chữ tiếng Việt hiển thị đúng dấu? Con dấu/nhiễu có che mất **hoàn toàn** giá trị mà nhãn vẫn đòi không? Nếu font lỗi dấu → sửa danh sách `FONTS_*` trong `src/data/render.py` thành font có trên máy.
3. Ghi `md5` của `val.jsonl` (in ra ở bước split) vào `EXPERIMENTS.md`. Từ giờ **không đổi val** nữa; đổi thì điểm cũ mất giá trị so sánh.

**Đưa dữ liệu lên GPU:** nén `data/` (`zip -r data.zip data`) rồi upload lên Colab/Kaggle, hoặc đẩy lên một **HF dataset private**: `huggingface-cli upload <user>/svlm-data data.zip --repo-type dataset --private`.

---

## Bước 3 · Train Run 1

```bash
python -m src.train.sft --config configs/run1_qwen3vl2b.yaml --check-only
python -m src.train.sft --config configs/run1_qwen3vl2b.yaml --overfit 16
python -m src.train.sft --config configs/run1_qwen3vl2b.yaml
```

| Lệnh | Phải thấy | Nếu không |
|---|---|---|
| `--check-only` | `[token audit]` có `over_max_length: 0`; `[masking check]` in ra đoạn bắt đầu bằng `{` | over > 0: giảm `pixels.max` hoặc tăng `max_length`. Masking sai: cập nhật Unsloth; báo Claude kèm log |
| `--overfit 16` | loss giảm từ ~1 xuống < 0.05; `[overfit] khớp hoàn toàn` gần 16/16 | loss đứng/NaN → lỗi masking hoặc fp16; dừng, không train thật |
| train thật | loss giảm mượt; log `VRAM đỉnh` | OOM → `per_device_bs: 1` (giữ `effective_bs: 16`) |

Thời gian dự kiến với ~4.400 mẫu × 2 epoch: T4 ~1.5–2 giờ, 24GB ~40–60 phút.
Checkpoint lưu mỗi 0.5 epoch trong `outputs/checkpoints/<run_id>/`. **Không chọn theo loss**: merge 2 checkpoint cuối, đưa Thọ chấm trên val, lấy cái điểm cao hơn.

---

## Bước 4 · Merge và kiểm tra

```bash
python -m src.train.merge --adapter outputs/checkpoints/<run_id>/checkpoint-XXX --out outputs/merged/<run_id>
```
Phải thấy: `[params] ... HỢP LỆ` (~2.13B), `[preprocessor] khóa pixels`, danh sách file đầy đủ.
Sau đó giao `outputs/merged/<run_id>` cho Thọ: chạy `vllm_infer` + `score` + `check_submission`.

**Điều kiện được nộp (Acceptance Gate, 05.5 §4.1):** `check_submission` PASS · `pure_json_rate ≥ 99.5%` · `truncation_rate = 0` · thời gian 50 ảnh < 120 s · điểm val tăng rõ so với lượt nộp trước.

---

## Bước 5 · Nộp bài

```bash
huggingface-cli upload <user>/<ten-trung-tinh> outputs/merged/<run_id> . --repo-type model
```
- Tạo repo **private** trước, chuyển sang **public ngay trước khi bấm nộp** (máy chấm cần public).
- Điền form: Model = `<user>/<ten-trung-tinh>` · Bộ đề `dev_quick_50` · System prompt = **copy nguyên văn** `prompts/system.txt` (lấy bản Thọ in ở chốt 8) · Temperature `0` · Top-p `1` · Max output tokens `2048` (nếu form không cho thì lấy mức tối đa, và báo Thọ đổi `--max_tokens` cho khớp).
- Ghi ngay 1 dòng vào `EXPERIMENTS.md`: run_id, repo, điểm val, điểm leaderboard. So `val_final - LB_final`: lệch > 0.08 → val đang quá dễ/khác đề thật, phải sửa dữ liệu trước khi nộp tiếp.

> ⚠️ **Vòng 2 dùng model của lượt nộp CUỐI CÙNG ở Vòng 1.** Lượt cuối phải là model tốt nhất, ổn định nhất và đủ nhanh. Không dùng lượt cuối để thử model mạo hiểm.

---

## Bước 6 · Vòng lặp cải tiến (synth_v2)

Đọc `error_taxonomy_counts` và 20 mẫu tệ nhất trong báo cáo của Thọ, sửa theo bảng:

| Lỗi nhiều nhất | Sửa ở đâu |
|---|---|
| E1 (JSON hỏng/cụt) | Kiểm `max_tokens`, kiểm masking; thêm mẫu bảng dài |
| E2 (bịa null) | Tăng `p` trong `inject_empty_field`, tăng `n_distract` trong `compile_p1` |
| E3 (sai key P2) | Sai luật cụ thể nào → thêm mẫu đối kháng trong `domains.py` (vd MST cạnh tên công ty, số trang, slogan) |
| E4 (sai 1–2 ký tự) | Nếu do nhiễu/con dấu → Thọ thử Run 3a (mở ViT) / 3b (tăng pixel) |
| E5 (nhầm vai trò) | Thêm chủ đề 2 bên đối xứng (Bên bán/Bên mua, Người gửi/Người nhận) |
| E6 (bảng) | Bảng nhiều dòng/cột hơn, bảng không kẻ dọc |
| E7 (`is_total_valid`) | Cân bằng 50/50 (`printed_total(p_wrong=0.5)`), thêm chiết khấu/thuế vào phép cộng |

**Thêm chủ đề mới** (mục tiêu 30, xem danh sách 30 chủ đề ở `docs/baseline/pipeline/05.1` §3.2): viết hàm `make_<ten>(rng) -> Doc` trong `src/data/domains.py` theo mẫu các hàm có sẵn, đăng ký vào `DOMAINS`, rồi kiểm nhanh:
```bash
python -m src.data.build --out /tmp/try --domains <ten> --n-train 5 --n-val 1 && python -m src.data.qc /tmp/try/records.jsonl
```
Long có thể viết song song các hàm chủ đề, vì mỗi hàm độc lập.

Sinh v2 với **seed khác** và thư mục mới, rồi gộp, giữ nguyên val cũ:
```bash
python -m src.data.build --out data/synth_v2 --n-train 190 --n-val 0 --seed 2027
python -m src.data.split --sources data/synth_v1 data/synth_v2 --golden data/golden/golden.jsonl --out data/splits
```
(Lưu ý `--n-val 0` để val không đổi; kiểm md5 `val.jsonl` giống lần trước.)

**Run 2a: chống lệch user prompt** (BTC chưa công bố user prompt thật): tạo `prompts/user_variants.json`
```json
{"user_part1": ["Trích xuất JSON theo schema:\n{schema}", "Đọc ảnh tài liệu và điền dữ liệu vào schema sau:\n{schema}"],
 "user_part2": ["Trích xuất toàn bộ thông tin trong ảnh thành JSON.", "Chuyển tài liệu trong ảnh thành JSON theo bộ quy tắc."]}
```
rồi đặt `user_prompt_aug: 0.3` trong config mới.

---

## Xử lý sự cố thường gặp

| Triệu chứng | Cách xử lý |
|---|---|
| Playwright báo không có trình duyệt | `playwright install chromium` (code tự thử thêm Chrome hệ thống) |
| Ảnh lỗi dấu tiếng Việt | Đổi font trong `FONTS_*` (`src/data/render.py`) sang font có sẵn: Arial, Times New Roman, Helvetica |
| `UnslothVisionDataCollator` báo lỗi tham số | `pip install -U unsloth unsloth_zoo` |
| Merge báo không tìm thấy base | Thêm `--base Qwen/Qwen3-VL-2B-Instruct` |
| Điểm local cao, leaderboard thấp | Nghi user prompt khác → Run 2a; nghi ảnh thật khác synth → tăng nhiễu/đa dạng bố cục |

---

## Run 2 (10/12) · synth_v2 + LoRA thị giác (D-013, D-014)

> Trên Colab dùng 2 notebook (2 runtime riêng): `notebooks/colab_run2_eval.ipynb` (Phần A: probe v1 — chạy ngay; Phần B/C: so Run 2 với v1 + cổng nộp tự động) và `notebooks/colab_run2_train.ipynb` (dữ liệu → check-only → overfit → train → merge). Các lệnh dưới đây là phiên bản chạy tay.

**Tối 09/12 · trên Mac**
```bash
# 1. Probe chẩn đoán model v1 (≈ 1.200 bản ghi, cần mạng cho font viết tay)
python -m src.data.probes --out data/probes --n 4
python -m src.data.qc data/probes/records.jsonl
open data/probes/images/occl_* data/probes/images/handwriting_* data/probes/images/photo_*   # tự xem bằng mắt
# 2. Sinh thử synth_v2 nhỏ để soi ảnh trước khi sinh thật
python -m src.data.build --out data/synth_v2_try --n-train 5 --n-val 0 --seed 2027 --preset v2
```
Soi kỹ ảnh `occlude`: giá trị bị che phải KHÔNG đọc được, nhãn bên cạnh phải còn đọc được.

**Colab (L4) · chấm probe v1**
```bash
python -m src.infer.vllm_infer --model AshieTran/svlm-doc-v1 --data data/probes/records.jsonl --out outputs/preds/run1_probes.jsonl
python -m src.eval.probe_report --pred outputs/preds/run1_probes.jsonl --data data/probes/records.jsonl --out outputs/reports/run1_probes.md
```

**Sáng 10/12 · sinh synth_v2 thật** (sau khi gộp domain của Long; `--domain-weights` theo kết quả probe/chủ đề yếu)
```bash
python -m src.data.build --out data/synth_v2 --n-train 150 --n-val 6 --seed 2027 --preset v2 \
  --domain-weights '{"bien_nhan_dat_coc": 1.3, "hop_dong_lao_dong": 1.3}'
python -m src.data.qc data/synth_v2/records.jsonl
python -m src.data.split --sources data/synth_v2/records.jsonl --out data/splits_v2
```
Val chấm vẫn là `data/splits/val.jsonl` cũ (md5 `1d72ac0f…`) + `data/probes` + REAL_VAL của Thọ.

**Colab · train**
```bash
python -m src.train.sft --config configs/run2_qwen3vl2b.yaml --check-only   # dòng [lora] phải đủ 4 vùng
python -m src.train.sft --config configs/run2_qwen3vl2b.yaml --overfit 16
python -m src.train.sft --config configs/run2_qwen3vl2b.yaml
```
OOM → đặt `train.per_device_bs: 2` (accum tự tăng, effective bs giữ 16).

**Điều kiện nộp run2** (tin nhắn phổ biến 09/12): REAL_VAL ≥ v1 + 3 điểm · pure_json ≥ 99,5% · val cũ không tụt > 2 điểm · probe không tụt so với v1 · check_submission PASS. Không đạt → lượt cuối nộp lại `svlm-doc-v1`.
