# Tổng Quan End-to-End Pipeline (`docs/baseline/pipeline/`)

> Tài liệu này cung cấp cái nhìn trực quan toàn bộ luồng dữ liệu, kiến trúc mô hình `Qwen3-VL-2B-Instruct` và chức năng từng giai đoạn trong thư mục `pipeline/`. Mọi định dạng file & chữ ký CLI tuân thủ [`CONTRACTS.md`](../../../CONTRACTS.md).

---

## 1. Sơ Đồ Trực Quan Pipeline & Kiến Trúc Mô Hình

```mermaid
flowchart LR
    subgraph P1["05.1 · Data Preparation"]
        AST["30 Chủ đề + 6 Luật P2<br/>(Faker + Jinja2 + Playwright)"] --> DEG["Degradation & 7 Chốt QC<br/>(Nghiêng, nhiễu, con dấu, negative)"]
        DEG --> SPL["Group Split<br/>train.jsonl | val.jsonl"]
        GOLD["6 Golden Samples<br/>(Smoke Test)"]
    end

    subgraph P2["05.2 · Input Processing"]
        PRM["Unified System Prompt<br/>(prompts/system.txt) + User P1/P2"] --> PROC["Qwen3VLProcessor (Lưới 32x32)<br/>Pixel Budget: 256..1024 tokens"]
        SPL --> PROC
        PROC --> MASK["Compact JSON +<br/>Assistant-Only Loss Masking"]
    end

    subgraph P3["04 & 05.3 · Model Architecture, SFT & Merge"]
        subgraph MODEL["Qwen3-VL-2B-Instruct (2.13B · No-Think)"]
            VIT["ViT 24L + DeepStack [5,11,17]<br/>(FROZEN ở Baseline Core)"] --> DEC["LLM Decoder 28L (GQA 16Q/8KV)<br/>LoRA r=16: q,k,v,o,gate,up,down"]
        end
        MASK --> MODEL
        MODEL --> MRG["Merge 16-bit Safetensors<br/>+ Khóa preprocessor_config"]
    end

    subgraph P4["05.4 · vLLM Inference & Gate"]
        MRG --> CHK["check_submission<br/>(<=2.5B, No-Think, vLLM Load)"]
        CHK --> VLLM["vLLM Engine Parity<br/>(temp=0.0, top_p=1.0, max=2048)"]
        SPL -.->|"val.jsonl"| VLLM
        GOLD -.->|"golden.jsonl"| VLLM
    end

    subgraph P5["05.5 · Evaluation & Submission"]
        VLLM --> SCR["Official scorer.py<br/>(0.4*P1 + 0.6*P2 · ANLS>=0.9)"]
        SCR --> ERR["Phân rã 7 nhóm lỗi E1..E7<br/>& Acceptance Gate"]
        ERR -->|"PASS"| HF["Public HF Repo + Form BTC<br/>(Quỹ 10 lượt nộp)"]
    end
```

---

## 2. Chức Năng & Giao Diện Từng Giai Đoạn

| Giai đoạn / Đặc tả | Chức năng cốt lõi | Đầu vào $\rightarrow$ Đầu ra |
|---|---|---|
| **[`04_BASELINE_ARCHITECTURE.md`](04_BASELINE_ARCHITECTURE.md)**<br>*(Kiến trúc mô hình)* | Đặc tả cấu trúc vi mô `Qwen3-VL-2B-Instruct` (`DeepStack`, lưới `32×32`, `Interleaved M-RoPE`), máy trạng thái rẽ nhánh P1/P2 từ 1 System Prompt duy nhất, ranh giới Frozen/Trainable và dự toán VRAM/Latency. | Config gốc HF $\rightarrow$ Bản thiết kế mô hình & giới hạn tài nguyên (T4/L4/A100). |
| **[`05.1_DATA_PREPARATION.md`](05.1_DATA_PREPARATION.md)**<br>*(data_preparation)* | Sinh dữ liệu tổng hợp *Single-AST Dual-Target* phủ 30 chủ đề cho cả P1 & P2, mô phỏng nhiễu tài liệu thật (nghiêng, con dấu đè số, ô trống `null`, `is_total_valid=false`, ảnh negative `{}`), chạy 7 chốt QC và chia `Group Split` chống rò rỉ. | Taxonomy 30 chủ đề + Hybrid Rulebook $\rightarrow$ `data/splits/{train,val}.jsonl` + `golden.jsonl`. |
| **[`05.2_INPUT_PROCESSING.md`](05.2_INPUT_PROCESSING.md)**<br>*(input_processing)* | Chuẩn hóa ảnh RGB/EXIF, khóa dải độ phân giải `256..1,024` visual tokens (tránh tràn context & bảo vệ hạn mức 3 phút), ghép hội thoại ChatML với Unified System Prompt, nén Compact JSON và che mặt nạ `labels = -100` cho phần `system`/`user`. | `train.jsonl` + `prompts/*.txt` $\rightarrow$ Batch tensor sẵn sàng cho `SFTTrainer`. |
| **[`05.3_FINE_TUNING.md`](05.3_FINE_TUNING.md)**<br>*(fine_tuning & merge)* | Huấn luyện QLoRA 4-bit (GPU 16GB) hoặc LoRA `bf16` (GPU $\ge 24$GB) trên LLM (`r=16`, đóng băng ViT ở vòng 1), chọn checkpoint theo điểm `scorer.py`, merge trọng số về **16-bit Safetensors** và khóa cứng `preprocessor_config.json`. | Batch tensor + Base Model $\rightarrow$ `outputs/checkpoints/<run_id>/` $\rightarrow$ `outputs/merged/<run_id>/`. |
| **[`05.4_INFERENCE_POSTPROCESSING.md`](05.4_INFERENCE_POSTPROCESSING.md)**<br>*(inference & submission_gate)* | Chạy suy luận mô phỏng 100% server chấm BTC bằng `vLLM` (`temperature=0.0, top_p=1.0, max_tokens=2048`), tuyệt đối không dùng code hậu xử lý sửa giá trị; kiểm duyệt mô hình qua 8 chốt chặn tự động của `check_submission`. | `outputs/merged/<run_id>/` + `val.jsonl` $\rightarrow$ `outputs/preds/<run_id>.jsonl` + báo cáo `PASS/FAIL`. |
| **[`05.5_EVALUATION.md`](05.5_EVALUATION.md)**<br>*(evaluation)* | Chấm điểm bằng `src/eval/scorer.py` gốc qua 3 tầng (`Golden` $\rightarrow$ `Fixed Val` $\rightarrow$ `dev_quick_50`), tự động phân rã **7 nhóm lỗi (`E1`–`E7`)** và áp dụng 4 tiêu chí `Acceptance Gate` trước khi chấp nhận cải tiến hoặc nộp bài. | `outputs/preds/<run_id>.jsonl` $\rightarrow$ `outputs/scores/<run_id>.json` + báo cáo lỗi `E1..E7`. |
