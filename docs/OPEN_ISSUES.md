# OPEN_ISSUES.md: Vấn đề tồn đọng sau Run 1 (09/12/2026, 18:30)

> Hiện trạng mới nhất (09/12 23:00) và phân công: `docs/tasks/STATUS.md`, `LONG.md`, `THO.md`.

> Tổng hợp từ: train Run 1, chấm vLLM 3 model trên val (357 mẫu), soi 20 mẫu tệ nhất, review PR #1.
> Số liệu: `EXPERIMENTS.md`; báo cáo đầy đủ: `outputs/scores/261209-1008_run1_final.json` (Drive).
> Mỗi vấn đề: **bằng chứng → giả thuyết → việc cần làm → cách kiểm chứng**. Ai nhận việc thì ghi tên vào cột Người.

**Mức ưu tiên:** P0 = chặn lượt nộp tiếp theo · P1 = đòn bẩy điểm lớn · P2 = nên làm · P3 = theo dõi.

---

## Tóm tắt hiện trạng
| Chỉ số | Run 1 `final` |
|---|---|
| val final / P1 / P2 | 0.9638 / 0.9585 / 0.9673 (trần 0.989 → đạt 97.4%) |
| golden (6 mẫu BTC) | 0.9818 (= trần golden) |
| Pure JSON / cắt cụt | 99.7% / 0% |
| Lỗi theo mẫu | E1=1 · E2=9 · E3=16 · E4=9 · E5=7 · E6=9 · **E7=27** |
| Yếu nhất | độ khó `hard` 0.953 · `hop_dong_lao_dong` 0.939 · `bien_nhan_dat_coc` 0.940 |

---

## A. Chất lượng model (đòn bẩy điểm)

| # | Vấn đề | Bằng chứng | Giả thuyết | Việc cần làm | Kiểm chứng | Ưu tiên | Người |
|---|---|---|---|---|---|---|---|
| A1 | **`is_total_valid` gần như đoán bừa** (E7) | 27 mẫu sai; ước tính ~50 mẫu val có trường này → sai ~50%. Chiếm 6/20 mẫu tệ nhất | Model 2B không suy luận nên không tự cộng được; tổng sai chỉ lệch nhỏ (±1k–50k) rất khó thấy | (1) Đếm chính xác: số mẫu có trường, tỉ lệ đúng, model nghiêng về `true` hay `false` · (2) Dữ liệu: cân bằng 50/50, thêm mức lệch lớn dễ thấy, thêm chiết khấu/thuế · (3) Nếu vẫn ≈ ngẫu nhiên: cân nhắc DPO (Run 4b) | Tỉ lệ đúng `is_total_valid` trên val ≥ 75% | P1 | Thọ (1), Quý (2) |
| A2 | **Sai key Phần 2** (E3) tập trung ở `bien_nhan_dat_coc` | 16 mẫu; 4/20 mẫu tệ nhất là biên nhận đặt cọc P2 | Nhãn dài/biến thể (`Họ tên người đặt cọc`, `Viết bằng chữ`...) hoặc trường trống chèn thêm (`inject_empty_field`) | Soi `show()` các mẫu E3 → xác định key nào sai, model sinh key gì → sửa generator hoặc guideline | E3 trên `bien_nhan_dat_coc` giảm về ~0 | P1 | Long |
| A3 | **Con dấu đè làm gãy JSON** (E1) | `hop_dong_lao_dong_00200_p2`: sinh `"cccd": null, "so_087012486599",` → JSON hỏng → 0 điểm cả mẫu; còn đọc sai 1 chữ số | Model lưỡng lự giữa "ô trống" và "đọc số dưới dấu" | synth_v2: con dấu đè lên **cả nhãn lẫn giá trị** nhưng nhãn vẫn đòi giá trị thật | pure JSON = 100% trên tập `hard` | P2 | Quý |
| A4 | Nhầm vai trò (E5) | 7 mẫu, có `hop_dong_thue_nha` P1 | Nhầm Bên A ↔ Bên B khi schema đổi tên key (`lessor`/`lessee`) | Thêm mẫu 2 bên đối xứng, đổi vị trí trái/phải, schema tên tiếng Anh đa dạng | E5 giảm | P2 | Quý |
| A5 | Bịa giá trị cho trường null (E2) | 9 mẫu | Trường gây nhiễu nghe hợp lý (`issue_date`, `email`...) | Xem cụ thể trường nào bị bịa trước khi sửa | E2 giảm | P2 | Thọ |
| A6 | Độ khó `hard` thấp nhất (0.953) | breakdown_by_difficulty | Nhiễu + phối cảnh + con dấu | Chờ A1–A3; nếu E4 (đọc sai ký tự) còn cao → Run 3a (mở ViT) / 3b (tăng pixel) | E4 giảm ≥ 15% | P3 | Thọ |

## B. Rủi ro tổng quát hóa (điểm val có thể "ảo")

| # | Vấn đề | Bằng chứng / lý do | Việc cần làm | Ưu tiên | Người |
|---|---|---|---|---|---|
| B1 | **Val sinh từ chính generator train** | Val chỉ khác bố cục (biến thể 4); golden đạt trần nhưng generator đã chỉnh theo golden (D-012) → không phải bằng chứng độc lập | Đọc chênh lệch `val − LB` của lượt #1. Lệch > 0.08 → val chưa đại diện | **P0** (chờ LB) | Cả đội |
| B2 | **Mới 12/30 chủ đề** | Đề thật phủ 30 chủ đề (slide 2) | Viết thêm hàm `make_<domain>` theo danh sách 05.1 §3.2; ưu tiên cụm chưa có: y tế–bảo hiểm, ngân hàng, vận tải/lưu trú, giáo dục | P1 | Long (viết domain), Quý (review + build) |
| B3 | **User prompt thật của BTC chưa biết** | Train 100% bằng 1 user prompt của notebook | Run 2a: `prompts/user_variants.json` + `user_prompt_aug: 0.3` | P1 | Quý |
| B4 | **Vòng 2 phải sửa system prompt trong 3 phút** | Model hiện chỉ thấy đúng 1 system prompt | synth_v2: ~15–20% mẫu có thêm 1 dòng chỉ dẫn phụ; chuẩn bị + đo 2–3 biến thể prompt | P1 (phải xong trước lượt nộp cuối Vòng 1) | Quý, Thọ đo |
| B5 | Loss train rất thấp (0.0007) | `final` chỉ hơn `ck417` 0.004 | Có thể đang học vẹt mẫu Faker. Theo dõi `val − LB`; nếu lệch lớn → tăng đa dạng dữ liệu thay vì train lâu | P3 | — |

## C. Công cụ & quy trình

| # | Vấn đề | Việc cần làm | Ưu tiên | Người |
|---|---|---|---|---|
| C1 | **T3 `check_submission` chưa có** | Lượt #1 đã kiểm tay qua notebook chấm; từ lượt #2 phải tự động | P0 | Thọ |
| C2 | PR #1: `--limit` lấy N mẫu đầu file (val sắp theo `sample_id`) → lệch golden + vài chủ đề | Lấy mẫu rải theo chủ đề, hoặc luôn chạy full val | P2 | Thọ |
| C3 | PR #1: handoff doc hướng dẫn "manifest 6 golden + 50 val" nhưng `val.jsonl` đã chứa golden | Sửa doc: chỉ dùng `val.jsonl`, golden đã tách trong `breakdown_by_source` | P3 | Thọ |
| C4 | Thời gian đang là trung bình theo lô (0.22 s/ảnh) | Đo thêm độ trễ **từng request** để ước tính cho kịch bản 3 phút Vòng 2 (không biết server BTC có chạy song song không) | P2 | Thọ |
| C5 | Phân tích lỗi bằng tay | Thêm vào `score.py` tỉ lệ đúng riêng của `is_total_valid` và bảng "key nào hay sai nhất" ở P2 | P2 | Thọ |

## D. Câu hỏi vẫn chờ BTC
1. Nguyên văn user prompt từng phần (→ B3).
2. Max output tokens tối đa trên form; giới hạn thời gian.
3. Phiên bản vLLM / transformers trên máy chấm (đã phòng bằng cách giữ cả `preprocessor_config.json` lẫn `processor_config.json`).
4. Có được dùng LLM công khai để tạo/gán nhãn dữ liệu train không (hiện không dùng; generator tự viết).
5. Phần 1 có ảnh negative không, đáp án kỳ vọng là gì (D-005).

## E. Đã giải quyết (để khỏi kiểm lại)
| Vấn đề | Kết quả |
|---|---|
| Collator Unsloth co ảnh về 512 px | `resize="max"`: collator đưa 264–1023 visual tokens |
| vLLM có đọc giới hạn pixel đã khóa? (D-008) | Có: Run 1 đo 264–1023 tokens trên 357/357 mẫu; Run 0b (không khóa) lên tới 1880 |
| transformers 5 không ghi `preprocessor_config.json` | `merge.py` khóa ở cả 2 file + chép file cũ |
| Greedy có tất định? | 6/6 output giống hệt qua 2 lần chạy |
| Pad token Unsloth làm model không dừng? | Không: truncation 0%, model dừng sau `}` |
| L4 bị nhận nhầm GPU nhỏ (4-bit) | Ngưỡng 20 GiB; L4 chạy LoRA bf16 |

---

## Nước đi tiếp theo (quyết định sau khi có điểm LB lượt #1)

**Làm ngay, không phụ thuộc LB:** C1 (Thọ) · A1 bước (1), A5 (Thọ) · A2 (Long) · B2 bắt đầu viết domain (Long) · chuẩn bị `user_variants.json` + biến thể system prompt (Quý).

| Điểm LB lượt #1 | Kết luận | Lượt #2 (Run 2) |
|---|---|---|
| ≥ 0.90 (gần val) | Val đáng tin; model tổng quát tốt | synth_v2 = v1 + chủ đề mới + sửa A1/A2/A3 + augment prompt (B3, B4) |
| 0.75 – 0.90 | Có khoảng cách miền vừa phải | Ưu tiên B2 (chủ đề) + B3 (user prompt) trước; sửa lỗi A sau |
| < 0.75 | Đề thật khác xa dữ liệu tổng hợp, hoặc lệch định dạng | Dừng tối ưu chi tiết; kiểm tra pure JSON/user prompt trên LB; xem lại giả định về bố cục, ảnh, chủ đề |

Nguyên tắc: mỗi lượt nộp đổi 1 nhóm biến; ghi `EXPERIMENTS.md` ngay; lượt cuối Vòng 1 = bản ổn định nhất (mang vào Vòng 2).
