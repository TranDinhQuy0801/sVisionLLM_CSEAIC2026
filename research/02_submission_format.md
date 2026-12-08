# Research 02: Phân tích form nộp bài chung khảo (09/12/2026)

## Form có gì
| Trường | Ý nghĩa |
|---|---|
| Model trên Hugging Face (`user/model`) | Một repo model hoàn chỉnh, **không có ô LoRA** → nộp **model đã merge**. Repo phải **public**. |
| Bộ đề | `dev_quick_50` (50 câu, chính thức) — chỉ bộ chính thức tính leaderboard |
| System prompt | **Một ô duy nhất** cho cả Phần 1 lẫn Phần 2 |
| Temperature / Top-p / Max output tokens | Tự chỉnh; mặc định 0 / 1 / 1024 |
| Ghi chú | 0 điểm nếu không trả **đúng một object JSON**; mỗi lúc chỉ 1 bài chờ/chấm |

## Câu hỏi đã được giải quyết
- Nộp merged (không phải adapter) → bẫy LoRA ViT và bug vLLM LoRA của Qwen3.5 **không còn ảnh hưởng**.
- Nộp qua HF Hub, repo public, không cần token.
- `submission_config.json` trong notebook không còn là định dạng nộp: prompt và sampling nhập trên form.

## Hệ quả cho pipeline
1. **Một system prompt chung cho 2 phần.** Model phải tự phân biệt: user message có schema → Phần 1; không có → Phần 2. Khi train, dùng **đúng một system prompt** cho cả hai loại mẫu (khác notebook mẫu dùng 2 prompt).
2. **User prompt do BTC đặt, đội không thấy.** Phải train với đúng user prompt BTC dùng khi chấm → cần hỏi BTC (xem dưới). Tạm thời giả định trùng `user_prompt_template` trong notebook; nên train với vài biến thể user prompt để chịu lệch.
3. **Không có ô `enable_thinking`.** Chọn bản không-thinking (Qwen3-VL-2B-**Instruct**). Với Qwen3.5-2B, sửa `chat_template` trong `tokenizer_config.json`/`chat_template.jinja` của repo merged để mặc định tắt thinking, nếu không model có thể sinh `<think>` → rủi ro 0 điểm.
4. **Ta kiểm soát toàn bộ file trong repo** → đòn bẩy hợp lệ:
   - `preprocessor_config.json`: chỉnh `min_pixels`/`max_pixels` để cân bằng độ phân giải ↔ tốc độ (cần kiểm tra vLLM có đọc đúng không).
   - `chat_template`: cố định cách ghép prompt.
5. **Max output tokens chỉnh được** → nâng lên (vd. 2048) cho tài liệu có bảng dài, tránh JSON bị cắt = 0 điểm. Cân với giới hạn thời gian.
6. **JSON nghiêm ngặt**: train để output là JSON thô, không code fence, không chữ thừa; tối ưu JSON gọn (không thụt lề) để tiết kiệm token.
7. **Repo public** → các đội khác xem được model. Đẩy lên ngay trước khi nộp, đặt tên trung tính.

## Cần hỏi BTC
1. User prompt cho từng phần là gì (nguyên văn)? Phần 1 schema được chèn vào user prompt thế nào?
2. Max output tokens tối đa cho phép? Giới hạn thời gian mỗi câu / cả bộ?
3. Parser có bóc JSON khỏi code fence / bỏ `<think>` không, hay yêu cầu output là JSON thuần?
4. Phiên bản vLLM chấm (để kiểm tra kiến trúc model hỗ trợ, vd. Qwen3.5)?
