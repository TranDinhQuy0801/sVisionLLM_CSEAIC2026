# Playbook cải tiến sau mỗi lượt nộp

> Dùng sau **mỗi** lượt nộp (bắt đầu từ lượt #1). Mục tiêu: **chẩn đoán trước, sửa sau**: mỗi vòng sửa → train → chấm mất ~2 giờ, đến 11/12 chỉ có ~4–5 vòng.
> Liên quan: `docs/baseline/pipeline/05.5_EVALUATION.md` (E1–E7), `docs/tasks/QUY.md` (Bước 6), `EXPERIMENTS.md`, `DECISIONS.md`.

---

## 0. Hiện trạng (09/12/2026)
- Chỉ train **1 model** (Run 1: Qwen3-VL-2B + synth_v1) làm **cả 2 phần** (thể lệ yêu cầu 1 model, form có 1 ô system prompt). Train trộn ~2.170 mẫu P1 + ~2.280 mẫu P2; model phân biệt 2 phần nhờ user prompt có/không có schema.
- Ứng viên thứ hai (Qwen3.5-2B, Run 4a) chỉ thử khi Run 1 đã có điểm và các hướng rẻ hơn đã ổn định.

## 1. Bước chẩn đoán đầu tiên: so val nội bộ với leaderboard

| Tình huống | Ý nghĩa | Đi tới |
|---|---|---|
| Val cao, LB thấp hơn nhiều (lệch > 0.08) | Model học tốt bài của mình nhưng **đề thật khác** (dữ liệu, user prompt, định dạng) | Nhóm A, B |
| Val thấp, LB thấp | Model **học chưa tới** | Bảng E1–E7 → nhóm C, D |
| P1 ổn, P2 thấp (hoặc ngược lại) | Lỗi riêng một phần | Nhãn/luật của phần đó (nhóm B) |
| `pure_json_rate` < 99.5% hoặc có `finish_reason = length` | Lỗi định dạng (E1): mất trắng cả mẫu | Nhóm A (max tokens) → B → C |

## 2. Các hướng chỉnh, từ rẻ đến đắt

### Nhóm A · Không cần train lại (phút), nhưng PHẢI đo trên val trước khi nộp
| Hướng | Khi nào | Lưu ý |
|---|---|---|
| Max output tokens | Có mẫu bị cắt (E1, `finish_reason = length`) | Tăng lên 2048 (hoặc mức tối đa form cho phép) |
| `max_pixels` trong `preprocessor_config.json` | Lỗi đọc chữ nhỏ (E4) nhiều | Lệch độ phân giải so với lúc train → chỉ thử, đo kỹ |
| Sửa system prompt | Xem mục 3: **rủi ro**, không phải "miễn phí" | Chỉ thay đổi nhỏ; đo bằng `vllm_infer --system <file_mới>` trên val |

### Nhóm B · Sửa dữ liệu (đòn bẩy lớn nhất)
| Hướng | Dấu hiệu |
|---|---|
| Thêm chủ đề (hiện 12/30) | Val cao, LB thấp; đề thật có loại tài liệu model chưa thấy |
| Đa dạng hình ảnh: bố cục, font, xoay 90°/180°, nhiễu giống ảnh chụp | Val cao, LB thấp |
| Sửa quy ước nhãn P2 (`header_info`, slogan vs `footer_note`, bảng không tiêu đề) | E3 cao: sai key → mất cả F1_schema (18%) lẫn F1_pair (42%) |
| Chống lệch user prompt (Run 2a: `user_variants.json`) | LB thấp bất thường so với val: **nghi phạm số 1** vì BTC chưa công bố user prompt |
| Biến thể system prompt khi train (mục 3) | Chuẩn bị cho Vòng 2 (sửa prompt trong 3 phút) |

### Nhóm C · Chỉnh cách train (chỉ khi lỗi chỉ rõ hướng)
| Lỗi | Hướng | Run |
|---|---|---|
| E4: sai 1–2 ký tự (đọc chữ) | Mở LoRA ViT; tăng độ phân giải | 3a, 3b |
| E3 cao dù nhãn đã đúng | Tăng rank (`r=32`, rsLoRA) hoặc số epoch | 3c |
| E2: bịa null / E7: sai `is_total_valid` | Tăng tỉ lệ mẫu tương ứng; sau đó mới DPO | data → 4b |

### Nhóm D · Đổi base model
- Qwen3.5-2B (Run 4a): mạnh hơn ~7 điểm trên benchmark tài liệu đa ngôn ngữ, nhưng đổi rất nhiều thứ cùng lúc. Nhớ tắt thinking trong chat template (merge.py tự làm).

## 3. Đổi system prompt có phải train lại không?
**Nguyên tắc (slide 8): prompt lúc train phải trùng prompt lúc chấm.** Model SFT học hành vi *trong ngữ cảnh* system prompt cụ thể đó.

| Mức thay đổi | Cần train lại? | Lý do |
|---|---|---|
| Không đổi: dán **nguyên văn** `prompts/system.txt` lên form | Không | Đúng phân phối đã học: **mặc định cho mọi lượt nộp** |
| Sửa nhỏ (thêm 1 dòng lưu ý, đổi vài chữ) | Không bắt buộc, nhưng **phải đo trên val** | Model thường vẫn làm đúng, có thể bỏ qua chỉ dẫn mới ("điếc prompt") hoặc tụt nhẹ |
| Viết lại luật / cấu trúc prompt | **Có** | Lệch phân phối lớn: model không còn nhận ra ngữ cảnh đã học |

Hệ quả cho chiến lược:
1. Mỗi lần muốn đổi system prompt cho lượt nộp → sửa `prompts/system.txt` → **train lại** với chính prompt đó (train & form luôn dùng cùng một file).
2. **Vòng 2 bắt buộc sửa system prompt trong 3 phút** mà không được train lại → phải huấn luyện model *chịu được* thay đổi nhỏ từ trước: ở synth_v2 cho ~15–20% mẫu train có thêm 1 dòng chỉ dẫn phụ trong system prompt (OQ-05 trong `06_EXPERIMENT_ROADMAP.md`), và luyện sẵn 2–3 biến thể prompt đã đo trên val.
3. User prompt do BTC đặt (đội không đổi được) → xử lý bằng augmentation user prompt (Run 2a).

## 4. Ba nguyên tắc
1. **Mỗi lượt nộp chỉ đổi 1 biến**, ghi ngay vào `EXPERIMENTS.md`.
2. **Chỉ nộp khi val tăng rõ** (Acceptance Gate, 05.5 §4.1). Quỹ 10 lượt.
3. **Lượt nộp cuối = model dùng cho Vòng 2** → bản ổn định nhất, đủ nhanh, chịu được sửa prompt nhỏ.
