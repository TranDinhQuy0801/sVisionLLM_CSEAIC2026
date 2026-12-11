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

## D-013 · synth_v2: dữ liệu có kiểm soát + negative cục bộ (gợi ý BTC)
- **Ngày:** 09/12/2026 · **Trạng thái:** Đã chốt
- **Bối cảnh:** LB dev_quick_50 = 84,41%, chung_khao = 82,54% trong khi val tự sinh = 96,4% → lệch phân phối có hệ thống (B1). BTC gợi ý: data train có kiểm soát, tránh học lan man; bổ sung negative (ảnh lóa, mờ, ô trống); LoRA ViT + merger.
- **Quyết định:** `build.py --preset v2`:
  - Negative cục bộ (`src/data/occlude.py`, 20% ảnh): che 1–3 giá trị bằng lóa/nhòe/mực → nhãn trường đó = `null` (key vẫn còn vì nhãn vẫn đọc được). Chỉ che giá trị xuất hiện đúng 1 lần trên trang; giữ ≥ 2 trường đọc được; che số tiền → bỏ `is_total_valid`.
  - Negative toàn phần 7% (thêm loại "cháy sáng toàn trang") và **thêm bản ghi P1** (mọi trường null, bảng = `[]`).
  - 45% ảnh hard đi nhánh ảnh chụp điện thoại (phối cảnh mạnh, bóng đổ, mờ chuyển động); 10% ảnh co về 520–720 px; 12% ảnh có giá trị viết tay mực xanh (font web).
  - `is_total_valid` 50/50, độ lệch tổng in sai trải 1–500 bước.
  - `--domain-weights` để tăng mẫu cho chủ đề yếu (kiểm soát phân phối theo kết quả probe).
- **Đo trước khi tin:** `src/data/probes.py` (17 probe, mỗi probe đổi đúng 1 yếu tố) + `src/eval/probe_report.py` (Δ ghép cặp so với `clean`).
- **Hệ quả:** Renderer bọc mỗi giá trị trong `<span class="v">` (không đổi hình ảnh) để lấy tọa độ; record có thêm trường phụ `aug`.

## D-014 · LoRA cho ViT + merger + deepstack merger, LR thị giác 0.25×, 1 epoch
- **Ngày:** 09/12/2026 · **Trạng thái:** Chờ kiểm `--check-only` trên GPU
- **Quyết định:** `configs/run2_qwen3vl2b.yaml`: `lora.vision: true`, `target_regex` liệt kê tường minh q/k/v/o/gate/up/down của LLM, qkv/proj/linear_fc1/linear_fc2 của ViT, linear_fc1/2 của `visual.merger` và `visual.deepstack_merger_list.*`. `sft.py` in số module LoRA theo vùng và DỪNG nếu bật vision mà thiếu vùng nào. LR phần thị giác = `vision_lr_mult` × lr (param group riêng). Train 1 epoch.
- **Lý do:** Model v1 chỉ học viết JSON, cách "nhìn" vẫn của model gốc; điểm yếu nghi ngờ nằm ở ảnh thật (chụp, mờ, viết tay). LR thấp cho ViT để không phá đặc trưng pretrain. 1 epoch vì v1 2 epoch học thuộc template (loss 0,0007).
- **Ràng buộc:** merge xong số tham số không đổi (LoRA hòa vào trọng số gốc) → vẫn 2,13B.

## D-015 · Alignment (DPO/GRPO) hoãn
- **Ngày:** 09/12/2026 · **Trạng thái:** Đã chốt cho Vòng 1
- **Lý do:** Vòng 1 đóng 11/12, chỉ kịp 1 vòng SFT. GRPO với VLM phải sinh nhiều output/ảnh, chậm và khó ổn định. DPO (chosen = GT, rejected = output sai của chính model) chỉ làm nếu SFT v2 xong và còn thời gian sáng 11/12. Vòng 2 dùng lại model lượt nộp cuối Vòng 1.

## D-016 · Chỉnh synth_v2 theo kết quả probe của v1
- **Ngày:** 09/12/2026 · **Trạng thái:** Đã chốt
- **Dữ liệu:** probe v1 (max_tokens 2048). Đọc theo khoảng cách tới trần (trần = GT chấm với chính nó; probe nhiều `null` có trần < 1). clean 0.987/0.989 · `long_table` gap 0.19 (7% cắt cụt, E4=30, E6=44) · `negative` 0.07 (P2 đúng `{}`, P1 bịa dòng bảng) · `photo` 0.055 · `lowres` 0.036 · `label_para` 0.027 · che cục bộ ~0.01 · `empty_heavy` 0.02 (E2=17). `is_total_valid` đúng 62,5%, GT=False bị đoán `true` 60/72.
- **Kết luận:** v1 chịu được hầu hết nhiễu tổng hợp; không nhiễu đơn lẻ nào giải thích được LB 84% → nguyên nhân chính nhiều khả năng là **loại tài liệu / nhãn / bố cục chưa gặp** (B2) → domain mới của Long + đa dạng nhãn là ưu tiên số 1.
- **Quyết định:** preset v2: bảng 12–30 dòng 12% · đổi nhãn 15% · bỏ trống nhiều 10% · che cục bộ giảm 20% → 10%. `max_length` 3072 → 5120, `per_device_bs` 2. Suy luận và form nộp: **max_tokens 4096**.

## D-017 · Run 3: sửa chỗ v2 thua v1, quay về công thức LoRA chỉ LLM
- **Ngày:** 10/12/2026 · **Trạng thái:** Đã chốt, train qua đêm
- **Kết quả Run 2 (v2, `261209-1711_qwen3vl2b_synthv2_vis_r16_final`) so với v1:** val 0,9608 vs 0,9639. Probe: thắng rõ `long_table` +0,067, `negative` +0,037, `label_para` +0,013; thua nhẹ diện rộng (`clean` −0,006, `dense` −0,009, `lowres` −0,010); thua rõ ở (a) `is_total_valid` đúng 64% → 44% (dữ liệu 50/50 xóa tiên nghiệm "đa số đúng", model vẫn không cộng được), (b) bố cục nhãn-nhỏ-nằm-trên-giá-trị (variant 4, chưa từng có trong train): E3 16 → 43, ghép nhầm nhãn–giá trị, (c) JSON hỏng 0,06% → 0,33%. LoRA ViT không cải thiện probe hình ảnh (`photo` −0,001).
- **Quyết định (`--preset v3`, `configs/run3_qwen3vl2b.yaml`):**
  - Bố cục 1–4 đều có trong train (val không còn đo bố cục chưa gặp; thước đo chính là LB + probe + REAL_VAL). 30% tài liệu có nhãn nhỏ/nhạt ở mọi bố cục.
  - Tổng in sai 30% (`P_WRONG_TOTAL`); đổi nhãn giảm 15% → 8%; giữ negative P1, bảng dài, che cục bộ, ảnh chụp, viết tay, độ phân giải thấp.
  - +10 domain (`src/data/domains_v3.py`): báo giá/đơn hàng, ủy nhiệm chi, kết quả xét nghiệm, hóa đơn nước/viễn thông, biên bản bàn giao, vé xe/tàu/máy bay, hóa đơn khách sạn, biên lai học phí, phiếu bảo hành/sửa chữa, biên lai chuyển khoản. Tổng 22 domain.
  - LoRA chỉ LLM (như v1), 2 epoch, `max_length` 5120, bs 2.
- **Chưa làm:** thử `min_pixels` 512 token (phóng to ảnh nhỏ) ở suy luận: không cần train lại, làm sau khi có Run 3.

---

## Trạng thái kiểm thử
| Module | Đã kiểm | Chưa kiểm |
|---|---|---|
| `src/data/*` | Build 12 chủ đề, 0 bản ghi bị QC loại; QC độc lập PASS; scorer GT-vs-GT: P1 = 1.000, P2 = 0.991 (trần do bất đối xứng `null` của scorer, xem 00_PROBLEM_ANALYSIS) | Chạy trên Mac (font khác) |
| `src/prompting.py` | Dựng hội thoại, co ảnh | Với processor Qwen3-VL thật |
| `src/train/merge.py` | Bước hậu xử lý (preprocessor, chat template, generation config, đếm tham số) trên repo giả | Merge thật (cần tải model) |
| `src/data/occlude.py`, `probes.py`, `build.py --preset v2` | Chạy với renderer giả: QC PASS (708 bản ghi probe, 528 bản ghi v2); nhãn null đúng trường bị che; `is_total_valid` 37/34 | Render Playwright thật trên Mac (font web cần mạng) |
| `src/train/sft.py` | Cú pháp; regex LoRA khớp đúng tên module Qwen3-VL (kiểm bằng tên mẫu) | **Toàn bộ trên GPU**: chạy `--check-only` rồi `--overfit 16` trước khi train thật |

## Nhật ký
- 09/12/2026: khởi tạo khi triển khai data → train → merge.
- 09/12/2026 tối: LB 84,41 / 82,54 → D-013 (synth_v2, probes), D-014 (LoRA thị giác), D-015 (hoãn alignment).

## D-018 · Run 4 chung kết: synth_v4 kiểu đề BTC + train tiếp từ v3 (11/12, đêm trước hạn 05:30)
- **Bằng chứng:** 5 ground truth mẫu (TRAIN_TUTORIAL) của BTC cho thấy: định dạng tiền/ngày lẫn lộn theo TỪNG Ô trong cùng tài liệu
  ("26.000đ" / "78.000 VNĐ" / "138,000 đ"; "22/03/2025" / "01-02-2025"); nhãn ghép "/" ("Chủ tài khoản / KH" → `chu_tai_khoan_kh`);
  viết tắt dày (Số HĐ, HTTT, DVT, SL, DG, TC, Điểm QT); mã "TR-01-4115"; tên đảo thứ tự kiểu Faker; địa chỉ không dấu phẩy;
  trường trộn chéo chủ đề; tổng in có thể sai; watermark đỏ "LƯU NỘI BỘ"/"BẢN SAO"; nền bàn xanh xám. synth_v1–v3 dùng 1 kiểu định dạng/tài liệu.
- **Quyết định:** `src/data/domains_v4.py` (5 họ `btc_*` khớp 5 gói), `render.btc_style`, `degrade.btc_photo`, preset `v4`;
  train TIẾP adapter v3 final (`init_adapter`), 1 epoch, lr 1e-4, + 900 ảnh v3 ôn bài; merge λ=1 và λ=0,8.
- **Cổng nộp:** chỉ gửi link nếu thắng `v3-wise08` ≥ 0,01 trên `val_v4` (kiểu BTC, chưa train) và không tụt > 0,01 trên val cũ.
  Không đạt → không gửi gì, BTC tự dùng v3-wise08 (84,38).
