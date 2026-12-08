# Hướng Dẫn Đọc Bộ Tài Liệu Baseline (`docs/baseline/`)

> **Dự án:** `sVisionLLM_CSEAIC2026` — Small VLM $\le 2.5\text{B}$ (`Qwen/Qwen3-VL-2B-Instruct`, Merged 16-bit, Unified System Prompt, chấm qua `vLLM`).
> **Hợp đồng kỹ thuật bắt buộc:** Đọc [`CONTRACTS.md`](../../CONTRACTS.md) trước khi triển khai bất kỳ module nào.

---

## 1. Mục Lục Tài Liệu (Đọc Theo Thứ Tự Từ Trên Xuống)

| Tài liệu | Đọc để nắm nội dung gì? |
|---|---|
| [`analysis/00_PROBLEM_ANALYSIS.md`](analysis/00_PROBLEM_ANALYSIS.md) | Thể lệ 2 phần thi (40%/60%), 6 luật Hybrid Rulebook, **3 bẫy toán học của `scorer.py`** và phân tích 6 mẫu Golden Samples. |
| [`research/03_RESEARCH.md`](research/03_RESEARCH.md) | Lý do chọn `Qwen3-VL-2B-Instruct`, so sánh các Small VLM $\le 2.5\text{B}$, chiến lược dữ liệu Synthetic & PEFT. |
| [`research/REFERENCES.md`](research/REFERENCES.md) | Danh mục 19 nguồn trích dẫn chính thức (BTC, arXiv, HF Model Cards, thư viện). |
| [`pipeline/README.md`](pipeline/README.md) | **Tổng quan trực quan toàn bộ Pipeline** (sơ đồ Mermaid nối `05.1` $\rightarrow$ `05.5` + khối mô hình `Qwen3-VL-2B`) và bảng chức năng từng giai đoạn. |
| [`pipeline/04_BASELINE_ARCHITECTURE.md`](pipeline/04_BASELINE_ARCHITECTURE.md) | Kiến trúc vi mô `Qwen3-VL-2B` (`DeepStack`, lưới `32×32`, GQA), ranh giới Trainable/Frozen và dự toán VRAM/Latency. |
| [`pipeline/05.1_DATA_PREPARATION.md`](pipeline/05.1_DATA_PREPARATION.md) | Đặc tả sinh dữ liệu tổng hợp 30 chủ đề (`Faker + Jinja2 + Playwright + Degradation`), 7 chốt QC & `Group Split`. |
| [`pipeline/05.2_INPUT_PROCESSING.md`](pipeline/05.2_INPUT_PROCESSING.md) | Khóa ngân sách pixel (`256..1,024` tokens), ChatML Unified Prompt, Compact JSON & `Assistant-Only Loss Masking`. |
| [`pipeline/05.3_FINE_TUNING.md`](pipeline/05.3_FINE_TUNING.md) | Cấu hình QLoRA 4-bit / LoRA bf16, siêu tham số khởi điểm, chọn checkpoint và xuất **Merged 16-bit**. |
| [`pipeline/05.4_INFERENCE_POSTPROCESSING.md`](pipeline/05.4_INFERENCE_POSTPROCESSING.md) | Suy luận `vLLM` mô phỏng máy chấm (`temp=0.0, max_tokens=2048`) và 8 chốt kiểm định `check_submission`. |
| [`pipeline/05.5_EVALUATION.md`](pipeline/05.5_EVALUATION.md) | Kiểm định 3 tầng (`Golden` $\rightarrow$ `Val` $\rightarrow$ `dev_quick_50`), phân loại 7 nhóm lỗi `E1..E7` và `Acceptance Gate`. |
| [`experiments/06_EXPERIMENT_ROADMAP.md`](experiments/06_EXPERIMENT_ROADMAP.md) | Lộ trình chạy thực nghiệm (`Run 0a..4b`), chiến thuật 10 lượt nộp Chung khảo & lưu ý chốt model cuối Vòng 1 cho Vòng 2. |

---

## 2. Gợi Ý Đọc Nhanh Theo Mảng Công Việc

*Không cần đọc hết cả 10 file cùng lúc — mỗi mảng chỉ cần mở đúng bộ tài liệu tương ứng:*

| Mảng triển khai | Bộ file cần đọc |
|---|---|
| **Bắt buộc chung** | [`CONTRACTS.md`](../../CONTRACTS.md) · [`EXPERIMENTS.md`](../../EXPERIMENTS.md) · `prompts/*` |
| **Nghiên cứu, Guideline P2 & Điều phối thí nghiệm** | `00_PROBLEM_ANALYSIS` · `03_RESEARCH` · `05.1_DATA_PREPARATION` · `06_EXPERIMENT_ROADMAP` |
| **Sinh dữ liệu, Huấn luyện SFT & Merge 16-bit** | `04_BASELINE_ARCHITECTURE` · `05.1_DATA_PREPARATION` · `05.2_INPUT_PROCESSING` · `05.3_FINE_TUNING` |
| **Suy luận `vLLM`, Chấm điểm, Unit Tests & Gate** | `00_PROBLEM_ANALYSIS` · `04_BASELINE_ARCHITECTURE` · `05.4_INFERENCE_POSTPROCESSING` · `05.5_EVALUATION` |

---

## 3. Tóm Tắt 5 Giai Đoạn Triển Khai

1. **GĐ 1 — Khóa quy chuẩn & dựng thước đo:** Hoàn thiện Guideline P2 + 30 chủ đề, chốt `val.jsonl`, dựng `vLLM + score.py + check_submission`, lấy 2 mốc Zero-shot (`Run 0a/0b`).
2. **GĐ 2 — Baseline Core v1 & Nộp Lượt #1:** Sinh `synth_v1`, SFT + Merge 16-bit (`Run 1`), nộp Lượt #1/10 để hiệu chuẩn `Local Val` vs `dev_quick_50`.
3. **GĐ 3 — Nâng cấp dữ liệu theo lỗi:** Mổ xẻ 7 nhóm lỗi `E1..E7`, thêm Prompt Perturbation & sinh `synth_v2` (xoay góc, con dấu đè số, bảng khó) cho Lượt #2–#4.
4. **GĐ 4 — Ablation kiến trúc & DPO:** Thử đơn biến mở khóa ViT, nâng pixel budget, đối chứng `Qwen3.5-2B`, DPO theo `scorer.py` cho Lượt #5–#9.
5. **GĐ 5 — Chốt sổ Vòng 1 & Chung kết 3 phút:** Nộp Lượt cuối Vòng 1 (#10) bằng bản ổn định + nhanh nhất (`< 120s`/gói đề, vì Vòng 2 bắt buộc dùng model nộp cuối Vòng 1) và chuẩn bị kịch bản tinh chỉnh System Prompt 3 phút.
