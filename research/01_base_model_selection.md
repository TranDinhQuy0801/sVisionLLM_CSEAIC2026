# Research 01: Chọn base model (cập nhật 08/12/2026)

## Ràng buộc (từ slide BTC)
- Tổng tham số ≤ 2.5B (ViT + projector + LLM).
- Chung khảo nộp **LoRA adapter + submission_config.json**; BTC nạp bằng **vLLM `--enable-lora`** trên `base_model` khai báo.
  → Base model phải được vLLM hỗ trợ **và** LoRA của nó phải thực sự có hiệu lực khi phục vụ bằng vLLM.
- Chung kết mới nộp full model đã merge.

## So sánh ứng viên

| Model | Tổng tham số | vLLM + LoRA | Doc benchmark đa ngôn ngữ (AVG, arXiv 2611.14758) | Ghi chú |
|---|---|---|---|---|
| Qwen2-VL-2B-Instruct (baseline BTC) | ~2.2B | ✅ ổn định | 35.3 | Thế hệ cũ, yếu nhất |
| **Qwen3-VL-2B-Instruct** | ~2.1B | ✅ (Qwen3VLForConditionalGeneration, LoRA ✅) | 48.1 | Attention chuẩn; OCR 32 ngôn ngữ; cùng họ với baseline → đổi pipeline ít nhất; FireRed-OCR-2B fine-tune từ model này đạt 92.94 OmniDocBench v1.5 |
| Qwen3.5-2B | ~2.3B | ⚠️ Có bug: LoRA bị bỏ qua (vLLM #49354, vLLM 0.22) hoặc crash (#36478, chính Qwen3.5-2B) | **55.4** (cao nhất) | Kiến trúc hybrid Gated DeltaNet; workaround duy nhất là merge → không dùng được cho chung khảo (chỉ nộp adapter) |
| InternVL3.5-2B | 2.3B | ✅ (InternVLChatModel, LoRA ✅) | 51.5 | Cần trust_remote_code; tiling 448px; chưa rõ Unsloth hỗ trợ tốt |
| LFM3-VL-2B | 1.92B | ❌ vLLM đang làm | (không có trong benchmark) | Loại |
| Gemma 4 E2B | 5.1B tổng | — | 50.6 | Vượt 2.5B, loại |

Lưu ý: benchmark trên chỉ gồm EN/FR/DE/IT/ES, không có tiếng Việt; dùng để so tương đối.

## Khuyến nghị
1. **Chính: Qwen3-VL-2B-Instruct.** Cân bằng tốt nhất giữa chất lượng và độ an toàn khi nộp qua vLLM LoRA; notebook BTC (Unsloth) chuyển sang gần như chỉ đổi tên model.
2. **Thử nghiệm song song (nếu còn thời gian): Qwen3.5-2B.** Mạnh hơn trên giấy, nhưng PHẢI tự kiểm chứng: train LoRA → serve bằng đúng phiên bản vLLM của BTC → so output base vs LoRA. Nếu giống hệt base = bug còn → bỏ.
3. **Dự phòng: InternVL3.5-2B.**

## Bẫy quan trọng phát hiện được
- **LoRA ở ViT có thể bị vLLM bỏ qua.** Notebook BTC đặt `finetune_vision_layers=True`, nhưng vLLM mặc định chỉ áp LoRA vào phần LLM (LoRA cho tower/connector là tính năng thử nghiệm, cần cờ riêng). Nếu BTC không bật cờ đó, phần học ở ViT mất khi chấm → điểm local cao hơn điểm leaderboard.
  → Mặc định train LoRA **chỉ trên LLM** (`finetune_vision_layers=False`), khớp khuyến nghị "Train mặc định: LoRA trên LLM" ở slide 13.
- **Luôn kiểm tra adapter bằng vLLM trước khi nộp**: chạy scorer trên output của vLLM, không phải của HF/Unsloth.

## Câu hỏi cần BTC xác nhận
1. Phiên bản vLLM dùng để chấm? Có bật `--enable-tower-connector-lora` không?
2. `base_model` được tự chọn (vd. `Qwen/Qwen3-VL-2B-Instruct`) hay phải nằm trong whitelist? Whitelist gồm những model nào?
3. `max-lora-rank` tối đa BTC cấu hình là bao nhiêu (giới hạn r khi train)?

## Cập nhật 09/12/2026: BTC khuyên nộp model đã merge
BTC trả lời: "để chắc ăn thì nên nộp merge model" (khi hỏi về LoRA ở ViT).

Hệ quả:
- **Bẫy LoRA ở ViT hết hiệu lực** nếu nộp merged: trọng số ViT đã fine-tune nằm sẵn trong model → có thể bật `finetune_vision_layers=True` khi lỗi chủ yếu là đọc sai ký tự/dấu.
- **Qwen3.5-2B trở lại cuộc chơi**: bug vLLM chỉ xảy ra với `--enable-lora`; workaround merge → serve như model thường cho kết quả khớp HF LoRA ~0.97 (vLLM #49354). Nên chạy song song Qwen3-VL-2B (chính) và Qwen3.5-2B (thử thách) rồi chọn theo điểm scorer trên output vLLM.
- **Merge vào base 16-bit, không merge vào base 4-bit**: dùng `save_pretrained_merged(..., save_method="merged_16bit")`. Nếu train QLoRA 4-bit, kiểm tra lại điểm sau merge (có thể lệch nhẹ, slide 18).
- Bản merged ~4.4 GB (16-bit) → kiểm tra giới hạn dung lượng upload.

Cần BTC xác nhận thêm:
1. Ở chung khảo có chính thức nhận merged model không (slide ghi chỉ nhận adapter)? Có tính vào 10 lượt nộp như bình thường?
2. `submission_config.json` khai báo thế nào khi nộp merged: `base_model` trỏ tới repo merged và bỏ `lora_path`?
3. Nộp qua HF Hub (repo public/private + token?) hay upload file?
