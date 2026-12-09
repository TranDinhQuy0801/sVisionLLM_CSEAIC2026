# Hiện trạng đội · cập nhật 09/12/2026, 23:00

> Cả đội đọc file này trước, rồi mở phiếu việc của mình: [`LONG.md`](LONG.md) · [`THO.md`](THO.md) · [`QUY.md`](QUY.md).
> Quyết định chi tiết: `DECISIONS.md` (D-013 → D-016) · số liệu: `EXPERIMENTS.md` · danh sách vấn đề: `docs/OPEN_ISSUES.md`.

## 1. Mốc thời gian

| Thời điểm | Việc |
|---|---|
| **10/12, 09:00** | Long: đợt 1 domain mới (≥ 5) đã merge · Thọ: REAL_VAL đợt 1 (≥ 20 ảnh) |
| **10/12, 12:00** | Long: đợt 2 domain mới · Thọ: REAL_VAL ≥ 40 ảnh → Quý sinh dữ liệu và train Run 2 |
| **10/12, tối** | Chấm Run 2 (val + probe + REAL_VAL), cổng nộp bài tự động |
| **11/12** | Nộp Run 2 nếu qua cổng; **lượt nộp cuối Vòng 1 = model dùng cho Vòng 2** |
| 12/12 | Vòng 2 |

## 2. Kết quả đến giờ

| Model | Val tự sinh (357) | Golden (6) | LB `dev_quick_50` | LB `chung_khao` |
|---|---|---|---|---|
| Zero-shot Qwen3-VL-2B | 0,398 | 0,449 | – | – |
| **v1** (`AshieTran/svlm-doc-v1`: SFT LoRA LLM, synth_v1, 2 epoch) | **0,964** | 0,982 | **84,41** | **82,54** |
| v1 + `max_tokens 4096` | – | – | 84,41 (y hệt) | – |

Đã dùng **4/10 lượt nộp**. Còn 6: dành cho Run 2 và lượt cuối.

## 3. Ta đang mất điểm ở đâu

**Val tự sinh cho 96,4% nhưng đề thật chỉ 83–84%.** Val sinh từ cùng generator với train, nên không đo được phần "lạ" của đề thật. Để tìm chỗ lệch, Quý dựng **17 probe**: cùng một tài liệu, mỗi lần chỉ đổi 1 yếu tố. Đo v1 trên probe được kết quả sau (gap = khoảng cách tới điểm tối đa có thể đạt):

| Yếu tố | Gap | Diễn giải |
|---|---|---|
| Bảng dài 18–35 dòng | **0,19** | Sai ký tự ở chữ nhỏ, lỗi bảng; 7% bị cắt ở 2048 token |
| Ảnh hỏng hoàn toàn (negative) | 0,07 | P2 trả `{}` đúng, nhưng **P1 bịa ra dòng bảng** |
| Ảnh chụp điện thoại | 0,055 | Sai ký tự (E4), sai key |
| Độ phân giải thấp | 0,036 | |
| Nhãn viết khác lúc train | 0,027 | Model dùng key quen thuộc thay vì đọc nhãn trên ảnh (E3) |
| Lóa / nhòe / mực che giá trị | ~0,01 | **v1 đã xử lý tốt** |
| Bố cục chưa gặp, viết tay, con dấu, chữ dày | 0,01–0,02 | Tốt |
| `is_total_valid` | đúng 62,5% | Gần như luôn trả `true` |

Nộp lại v1 với `max_tokens 4096` cho đúng 84,41 → **đề thật không có câu nào bị cắt cụt**.

**Kết luận:** v1 chịu được hầu hết nhiễu ta giả lập được, nên không yếu tố nào trong bảng giải thích nổi 13 điểm mất trên đề thật. Nghi phạm chính còn lại: **loại giấy tờ, cách đặt nhãn, bố cục mà ta chưa sinh** (mới có 12/30 chủ đề, mỗi trường chỉ 1–3 cách viết nhãn).

## 4. Hướng đi Run 2

| Hướng | Ai | Vì sao |
|---|---|---|
| **Thêm domain mới, mỗi trường 2–4 cách viết nhãn** | **Long** | Đòn bẩy lớn nhất (mục 3) |
| **REAL_VAL: 40–50 ảnh giấy tờ thật, gán nhãn tay** | **Thọ** | Thước đo duy nhất không bị "ảo" như val tự sinh. Thiếu nó thì cổng nộp bài chỉ dựa trên dữ liệu tự sinh |
| synth_v2: P1 negative, `is_total_valid` 50/50, bảng dài, đổi nhãn, ảnh chụp, viết tay, che cục bộ | Quý | Sửa các gap ở mục 3 (D-013, D-016) |
| LoRA cho ViT + merger, 1 epoch | Quý | Gap ảnh chụp / độ phân giải thấp; v1 2 epoch đã học thuộc template (D-014) |
| Alignment DPO/GRPO | – | Hoãn, không kịp kiểm chứng trước 11/12 (D-015) |

## 5. Rủi ro đang mở
- **Thời gian Vòng 2:** BTC chấm 50 câu mất ~2–2,5 phút; Vòng 2 cho 3 phút chạy. Không được làm output dài thêm. Đang chờ BTC trả lời giới hạn tính thế nào.
- **Prompt Vòng 2:** model chỉ quen 1 system prompt. Sửa prompt trong 3 phút có thể làm tụt điểm (B4, chưa xử lý).
- **Lượt nộp cuối = model Vòng 2:** không nộp thử nghiệm vào lượt cuối.
- **Thể lệ:** không dùng ChatGPT/Claude/Gemini để sinh nội dung dữ liệu hoặc gán nhãn.
