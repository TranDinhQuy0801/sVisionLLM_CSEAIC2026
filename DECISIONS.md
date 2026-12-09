# DECISIONS.md: Quyết định triển khai (data → train → merge)

Ghi theo dạng: **bối cảnh → quyết định → lý do → khi nào xem lại**. Quyết định bị đổi thì không xóa, đánh dấu "Đã thay thế bởi D-xxx".
Đặc tả gốc: `docs/baseline/` (Long). File này chỉ ghi những chỗ triển khai **chọn cụ thể** hoặc **lệch** khỏi đặc tả.

---

## D-001 · Một module dựng hội thoại dùng chung cho train và infer
- **Ngày:** 09/12/2026 · **Trạng thái:** Đã chốt
- **Quyết định:** `src/prompting.py` (`load_prompts`, `load_image`, `build_messages`, `load_records`) là nơi DUY NHẤT ghép system/user prompt và xử lý ảnh. `src/train/sft.py` dùng nó; `src/infer` (Thọ) nên import cùng module.
- **Lý do:** Slide 8/14 của BTC: prompt lúc train phải trùng prompt lúc chấm. Một chỗ duy nhất thì không thể lệch.

## D-002 · synth_v1 có 12 chủ đề (chưa đủ 30)
- **Ngày:** 09/12/2026 · **Trạng thái:** Tạm thời
- **Quyết định:** `src/data/domains.py` hiện có 12 chủ đề phủ đủ các dạng cấu trúc: trường phẳng, trường trống, nhãn ở vùng đầu trang (MST/Hotline), nhóm lồng (Bên A/B, Người gửi/nhận, Bên bán/mua), bảng, phép cộng `is_total_valid`, hóa đơn in nhiệt.
- **Lý do:** Hạn Vòng 1 là 11/12; ưu tiên có lượt nộp #1 sớm. Mỗi chủ đề mới chỉ là một hàm `make_<domain>(rng) -> Doc` đăng ký vào `DOMAINS`, nên mở rộng song song được.
- **Xem lại khi:** Có kết quả lượt nộp #1 → bổ sung đủ 30 chủ đề cho synth_v2 (ưu tiên chủ đề có lỗi cao).

## D-003 · Kiến trúc sinh dữ liệu "Single-AST Dual-Target"
- **Ngày:** 09/12/2026 · **Trạng thái:** Đã chốt
- **Quyết định:** `Doc` AST (`doc_ast.py`) → `compile.py` sinh nhãn P1/P2; `render.py` vẽ HTML từ CÙNG AST; nhãn P2 dùng `normalize_key` import từ `src/eval/scorer.py` (không chép lại).
- **Lý do:** Ngưỡng ANLS ≥ 0.9 làm chuỗi ngắn sai 1 ký tự là mất điểm → nhãn phải khớp ảnh tuyệt đối. Chuỗi in hoa được viết hoa sẵn trong dữ liệu, không dùng CSS `text-transform`.
- **Kiểm chứng:** QC chốt 6 so mọi giá trị nhãn với `innerText` của trang đã render: 0 lỗi trên ~1.000 ảnh thử.

## D-004 · Biến thể bố cục 4 chỉ dành cho val
- **Ngày:** 09/12/2026 · **Trạng thái:** Đã chốt
- **Quyết định:** Train dùng bố cục 1–3 (dòng `Nhãn: giá trị`, lưới 2 cột, bảng key-value); val dùng bố cục 4 (nhãn nhỏ phía trên giá trị). P1 và P2 của cùng ảnh luôn cùng tập; `split.py` assert không có `group_id` chung giữa train/val.
- **Lý do:** Đo khả năng tổng quát hóa sang bố cục chưa thấy (05.1 §3.4), không phải học vẹt vị trí.

## D-005 · Ảnh negative chỉ sinh bản ghi Phần 2
- **Ngày:** 09/12/2026 · **Trạng thái:** Tạm thời
- **Quyết định:** Ảnh trắng/mờ/nhiễu (~5%) → chỉ bản ghi P2 với GT `{}`. Không sinh P1 cho ảnh negative.
- **Lý do:** Slide 2 chỉ nhắc ảnh negative ở Phần 2; chưa biết BTC kỳ vọng gì cho P1 trên ảnh trắng (toàn null?). Tránh dạy hành vi chưa chắc đúng.
- **Xem lại khi:** Lượt nộp cho thấy P1 có mẫu negative, hoặc BTC xác nhận.

## D-006 · Chèn trường "có nhãn nhưng ô trống" cho ~35% tài liệu
- **Ngày:** 09/12/2026 · **Trạng thái:** Đã chốt
- **Quyết định:** `inject_empty_field()` thêm một nhãn trống (Ghi chú, Email, Người duyệt...) nếu tài liệu chưa có ô trống nào. Thực đo: 47% mẫu P2 có ít nhất một `null`.
- **Lý do:** 05.1 §3.3 yêu cầu ≥ 35% để rèn kỷ luật `null` (Luật 6).

## D-007 · `is_total_valid`: ~45% tổng in trên ảnh cố tình sai
- **Ngày:** 09/12/2026 · **Trạng thái:** Đã chốt
- **Quyết định:** Các chủ đề có phép cộng (hóa đơn, phiếu lương, tiền điện, phiếu xuất kho) in tổng sai với xác suất 0.45; schema P1 hỏi `is_total_valid` ở 70% mẫu đó. Thực đo: 55% true / 45% false.
- **Lý do:** Không cho model đoán mò `true` (05.1 §3.3).

## D-008 · Ngân sách pixel khóa ở CẢ hai đầu
- **Ngày:** 09/12/2026 · **Trạng thái:** Đã chốt
- **Quyết định:** 256..1024 visual tokens (`262,144..1,048,576` px). Lúc train: `load_image()` tự co ảnh + gán vào image processor. Lúc nộp: `merge.py` ghi vào `preprocessor_config.json` (`size.shortest_edge/longest_edge` + `min_pixels/max_pixels`).
- **Còn mở:** vLLM của BTC có đọc đúng các khóa này không → Thọ kiểm bằng vLLM cục bộ (05.2 §10).

## D-009 · Merge bằng PEFT trên base bf16 (không dùng `save_pretrained_merged` của Unsloth)
- **Ngày:** 09/12/2026 · **Trạng thái:** Đã chốt
- **Quyết định:** `src/train/merge.py` nạp base bf16 bằng transformers + `PeftModel.merge_and_unload()`. Nếu adapter được train trên bản `*-bnb-4bit` của Unsloth, tự đổi về base 16-bit tương ứng. Sau đó: khóa preprocessor, tắt thinking trong chat template (nếu có), generation config greedy, đếm tham số từ header safetensors.
- **Lý do:** Chạy được trên CPU, không phụ thuộc Unsloth; tránh tuyệt đối merge vào 4-bit (05.3 §3.3).

## D-010 · Trường phụ trong record
- **Ngày:** 09/12/2026 · **Trạng thái:** Đã chốt (bổ sung CONTRACTS.md)
- **Quyết định:** Ngoài 8 trường bắt buộc, bản ghi có thêm `split`, `group_id`, `template_variant` (và `difficulty_raw` với golden). Các module khác được phép bỏ qua.

## D-011 · Golden samples tải trên máy đội
- **Ngày:** 09/12/2026 · **Trạng thái:** Đã chốt
- **Bối cảnh:** Môi trường dev của Claude không truy cập được Hugging Face.
- **Quyết định:** `python -m src.data.golden` chạy trên máy đội → `data/golden/golden.jsonl`; độ khó gốc (vd `L1`) giữ ở `difficulty_raw`, `difficulty` đặt `medium` để qua QC.

## D-012 · Điều chỉnh generator theo 6 golden samples
- **Ngày:** 09/12/2026 · **Trạng thái:** Đã chốt
- **Bối cảnh:** Đọc golden.jsonl thấy: P1 của cả 3 golden đều hỏi `bank_swift_code` / `branch_code` / `approver_name` (đáp án null); cột bảng P1 có kiểu `"string"` (không phải `"string | null"`); ô bảng ghi kèm đơn vị (`"70,000 đ"`); MST dùng key `tax_id`; nhãn `SĐT liên hệ` → `customer_phone`.
- **Quyết định:** Thêm 3 trường gây nhiễu chung vào mọi tài liệu P1; kiểu cột bảng ngẫu nhiên `"string"`/`"string | null"`; 40% hóa đơn in nhiệt ghi đơn vị trong ô bảng; thêm từ đồng nghĩa `tax_id`, `customer_phone`; đổi nhãn SĐT ở biên nhận đặt cọc (hết lỗi trùng key với "Điện thoại" ở đầu trang: 3 ảnh bị loại trước đó).
- **Hệ quả:** synth_v1 sinh lại trước khi train lần đầu → md5 val mới.

---

## Trạng thái kiểm thử
| Module | Đã kiểm | Chưa kiểm |
|---|---|---|
| `src/data/*` | Build 12 chủ đề, 0 bản ghi bị QC loại; QC độc lập PASS; scorer GT-vs-GT: P1 = 1.000, P2 = 0.991 (trần do bất đối xứng `null` của scorer, xem 00_PROBLEM_ANALYSIS) | Chạy trên Mac (font khác) |
| `src/prompting.py` | Dựng hội thoại, co ảnh | Với processor Qwen3-VL thật |
| `src/train/merge.py` | Bước hậu xử lý (preprocessor, chat template, generation config, đếm tham số) trên repo giả | Merge thật (cần tải model) |
| `src/train/sft.py` | Cú pháp | **Toàn bộ trên GPU**: chạy `--check-only` rồi `--overfit 16` trước khi train thật |

## Nhật ký
- 09/12/2026: khởi tạo khi triển khai data → train → merge.
