# 00. Phân Tích Bài Toán, Thể Lệ & Dữ Liệu Golden Samples

> **Phạm vi tài liệu:** Tổng hợp toàn bộ yêu cầu chính thức từ Ban Tổ Chức (BTC), đối chiếu sự khác biệt giữa Slide/Notebook hướng dẫn với Hệ thống nộp bài thực tế, phân tích toán học hàm chấm điểm (`scorer.py`) và mổ xẻ chi tiết 6 mẫu `Golden Samples`.

---

## 1. Tổng Quan Cuộc Thi & Mục Tiêu Bài Toán

### 1.1. Bối cảnh (Verified Facts)
- **Cuộc thi:** Hội thi Kỹ thuật AI 2026 — *Thách thức Mô hình Thị giác nhỏ (Small VLM Challenge)*, Khoa Khoa học & Kỹ thuật Máy tính (CSE), Trường ĐH Bách Khoa – ĐHQG-HCM.
- **Nhiệm vụ cốt lõi:** Huấn luyện **một** mô hình thị giác – ngôn ngữ nhỏ (**Small VLM**) duy nhất nhận đầu vào là **ảnh tài liệu tiếng Việt** và sinh đầu ra là **một JSON object hợp lệ**, giải quyết đồng thời hai bài toán:
  1. **Phần 1 — Schema-Guided Extraction (trọng số 40%):** Đầu vào gồm `ảnh tài liệu + JSON Schema động` (thay đổi theo từng mẫu). Mô hình ánh xạ ngữ nghĩa nhãn tiếng Việt trên ảnh sang các key trong schema, xử lý trường vắng mặt/ô trống bằng `null`, và kiểm tra chéo phép tính số học cho trường `is_total_valid` (nếu schema yêu cầu).
  2. **Phần 2 — Schema Induction theo Hybrid Rulebook của BTC (trọng số 60%):** Đầu vào chỉ gồm `ảnh tài liệu` (không có schema). Mô hình tự phát hiện toàn bộ thông tin, chuẩn hóa nhãn thành key theo hàm `normalize_key`, áp dụng 3 key cố định cho vùng không nhãn, gom nhóm mục trùng nhãn thành nested object, và biểu diễn bảng thành `List[Dict]`.

### 1.2. Các vòng thi & Ràng buộc vận hành
| Hạng mục | Quy định từ Slide & Thể lệ (`context/details.png`, Slide 2–6, 18–19) | Thực tế Hệ thống nộp & Hợp đồng nhóm (`research/02`, `CONTRACTS.md`) |
|---|---|---|
| **Giới hạn tham số** | Slide Online Session chốt cứng: **Tổng tham số $\le 2.5\text{B}$** (`ViT + projector + LLM`). *(Lưu ý: văn bản giới thiệu ban đầu ghi $\le 2\text{B}$, nhưng Slide chính thức cập nhật $\le 2.5\text{B}$ để bao hàm `Qwen2-VL-2B` ~2.21B).* | Kiểm tra tự động tổng tham số safetensors $\le 2.5\text{B}$ qua `check_submission`. |
| **Gói nộp Vòng 1 (Chung khảo / Public Test)** | Slide ghi nộp `LoRA adapter + submission_config.json` (tối đa **10 lượt nộp** hợp lệ, bài lỗi hủy không tính). | **Form nộp thực tế chỉ nhận 1 Hugging Face Repo (`user/model`) ở chế độ Public** (không có ô nhập LoRA riêng) $\rightarrow$ **Bắt buộc nộp Full Merged Model (16-bit)**. |
| **Cấu hình Prompt khi chấm** | `submission_config.json` trong notebook tách riêng `part1_schema_guided` và `part2_schema_induction` (2 system prompt khác nhau). | Form nộp thực tế chỉ có **01 ô System Prompt duy nhất** dùng chung cho cả Phần 1 và Phần 2; User Prompt do hệ thống BTC tự truyền. |
| **Vòng 2 (Chung kết / Private Test)** | Top 4 đội thi trực tiếp. Mỗi lượt gồm: **3 phút** chỉnh System Prompt + **3 phút** để mô hình xử lý toàn bộ gói câu hỏi Private Test. | Yêu cầu tốc độ suy luận (throughput/latency) cực kỳ khắt khe trên `vLLM` (không được để ảnh quá lớn hoặc sinh `<think>` dài gây timeout). |
| **Quy định sử dụng AI ngoài** | **Cấm tuyệt đối** gọi API thương mại/công khai (ChatGPT, Claude, Gemini...) trong lúc thi. Mọi kết quả dự thi phải sinh từ model tự huấn luyện. | Tuân thủ 100%. Dữ liệu huấn luyện dùng bộ sinh tổng hợp (Faker + Jinja2 + Playwright) + kiểm định theo Rulebook. |

---

## 2. Đặc Tả Kỹ Thuật Hai Phần Thi & Bộ Quy Tắc Hybrid Rulebook

### 2.1. Phần 1: Schema-Guided Extraction (40% tổng điểm)
- **Đầu vào:** Ảnh tài liệu + chuỗi `schema_json` mô tả cấu trúc đích (kiểu dữ liệu dạng `"string | null"`, `"boolean"`, nested dict `{"full_name": "string | null"}`, hoặc mảng bảng `[{"item_name": "string", ...}]`).
- **4 Yêu cầu bắt buộc:**
  1. **Semantic Mapping (Ánh xạ ngữ nghĩa):** Nhãn trên ảnh là tiếng Việt đa dạng (`Số phiếu`, `Số tiền cọc`, `Thành tiền`, `SĐT liên hệ`), trong khi key của `schema_json` thường là tiếng Anh hoặc hỗn hợp (`receipt_number`, `deposit_amount`, `amount`, `customer_phone`, `ben_a.full_name`).
  2. **Disambiguation (Phân biệt thực thể dễ nhầm):** Phân biệt đúng vai trò ngữ cảnh như `MST bên bán` vs `MST bên mua`, `Họ tên Bên A` vs `Họ tên Bên B`, `Người lập` vs `Người duyệt`.
  3. **Strict Null Discipline (Kỷ luật `null`):** Khi một key trong `schema_json` không xuất hiện trên ảnh (ví dụ `bank_swift_code`, `branch_code`, `approver_name`), bị che khuất, hoặc có nhãn nhưng giá trị bỏ trống (`Ghi chú: ..........`), bắt buộc trả JSON `null` (không trả `""`, không bịa `"Không có"`).
  4. **Arithmetic Cross-Check (`is_total_valid`):** Nếu schema yêu cầu trường boolean `is_total_valid`, mô hình phải đối chiếu phép tính tổng tiền từ các dòng chi tiết/thuế/chiết khấu trên ảnh và trả `true` hoặc `false` chính xác.

### 2.2. Phần 2: Schema Induction — 6 Luật Hybrid Rulebook của BTC (60% tổng điểm)
Đầu vào chỉ có ảnh tài liệu (thuộc **30 chủ đề**, bao gồm cả ảnh negative trắng/mờ hoàn toàn). Mô hình phải tuân thủ nghiêm ngặt 6 luật:

| Luật | Tên quy tắc | Đặc tả chính thức | Ví dụ chuẩn từ Slide & Golden Samples |
|---|---|---|---|
| **Luật 1** | **Ánh xạ nguyên văn (`normalize_key`)** | Mọi nhãn văn bản có trên ảnh phải chuyển thành key đúng theo hàm `normalize_key(text)`. **Cấm tự suy diễn hoặc dịch sang tên tiếng Anh/tên "đẹp" hơn.** | `SĐT liên hệ:` $\rightarrow$ `"sdt_lien_he"`<br>`Đơn giá (VNĐ)` $\rightarrow$ `"don_gia_vnd"` |
| **Luật 2** | **3 key cố định cho vùng không nhãn** | Các vùng văn bản đứng độc lập không có tiền tố nhãn chỉ được phép dùng tối đa 3 key: `document_title` (tiêu đề tài liệu), `header_info` (thông tin đơn vị đầu trang), `footer_note` (ghi chú cuối trang). Không có vùng nào thì **không sinh key đó**. | `"document_title": "HÓA ĐƠN BÁN LẺ"`<br>`"header_info": "SIÊU THỊ MINH AN 12 Nguyễn Huệ, Q.1"` |
| **Luật 3** | **Có nhãn thắng Không nhãn** | Nếu một dòng ở đầu/cuối trang có tiền tố nhãn rõ ràng (dù nằm cạnh tên công ty ở header), bắt buộc tách thành key riêng theo Luật 1, không gộp vào `header_info` hay `footer_note`. | Ở đầu trang có `MST: 0312345678` $\rightarrow$ tách riêng `"mst": "0312345678"`, phần tên & địa chỉ công ty không nhãn mới vào `"header_info"`. |
| **Luật 4** | **Bỏ qua nhiễu & Xử lý Negative** | Bỏ qua hoàn toàn: số trang (`Trang 1/1`, `Trang 1/2`), watermark (`BẢN SAO`), con dấu đỏ đè lên, slogan chung (`Cảm ơn quý khách!`).*(Lưu ý phân biệt với ghi chú nghiệp vụ như `"Quý khách vui lòng giữ hóa đơn để đối soát."` được tính là `footer_note` trong `golden_03_p2`)*. **Ảnh trắng hoặc mờ hoàn toàn không đọc được $\rightarrow$ trả `{}`.** | `Trang 1/1`, watermark `BẢN SAO` trên `golden_02` đều bị loại bỏ khỏi JSON đầu ra. |
| **Luật 5** | **Lồng cấp & Bảng biểu** | Các khối có cấu trúc lặp nhãn theo phân nhóm (như `Bên A` / `Bên B` cùng có `Họ và tên`, `SĐT`) gom thành nested object (`ben_a`, `ben_b`). Bảng biểu gom thành `List[Dict]`: tiêu đề bảng (nếu có, vd `Chi tiết hàng hóa`) làm key của mảng (`chi_tiet_hang_hoa`); tiêu đề cột làm key từng phần tử. | `"ben_a": {"ho_va_ten": "...", "sdt": "..."}`<br>`"chi_tiet_hang_hoa": [{"ten_hang": "...", "sl": "2", "thanh_tien": "..."}]` |
| **Luật 6** | **Value nguyên văn & Ô trống** | Mọi giá trị trích xuất giữ nguyên văn bản gốc dạng `string` (giữ nguyên dấu phẩy/chấm phân cách hàng nghìn và đơn vị tiền tệ như `"2,000,000 đ"`). Nhãn có mặt trên ảnh nhưng phần giá trị để trống (`.....`) $\rightarrow$ `null`. | `"so_tien_coc": "2,000,000 đ"`<br>`"ghi_chu": null` |

#### Đặc tả hàm `normalize_key(text)` chính thức
```python
def normalize_key(text: str) -> str:
    if not text:
        return ""
    s = str(text).strip().lower().replace("đ", "d").replace("Đ", "d")
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return re.sub(r"_+", "_", s).strip("_")
```

---

## 3. Phân Tích Toán Học Cơ Chế Chấm Điểm (`src/eval/scorer.py`)

### 3.1. Công thức tổng hợp
$$\text{Final Score} = 0.4 \times \text{Score}_{\text{Part 1}} + 0.6 \times \text{Score}_{\text{Part 2}}$$

Trong đó:
- $\text{Score}_{\text{Part 1}} = \text{Value F1}$ trên tập các trường lá (leaf fields) của schema.
- $\text{Score}_{\text{Part 2}} = 0.3 \times F1_{\text{schema}} + 0.7 \times F1_{\text{pair}}$:
  - $F1_{\text{schema}}$ (đóng góp $0.6 \times 0.3 = \mathbf{18\%}$ tổng điểm): F1 trên tập `key_path` sau khi làm phẳng (flatten) và căn chỉnh bảng bằng **Hungarian Matching** (`scipy.optimize.linear_sum_assignment`).
  - $F1_{\text{pair}}$ (đóng góp $0.6 \times 0.7 = \mathbf{42\%}$ tổng điểm): F1 trên các cặp `(key_path, value)` vừa khớp đúng `key_path` vừa thỏa `values_match(pred_val, gt_val) == True`.

### 3.2. Ba hệ quả toán học sống còn từ `scorer.py` (Verified Code Analysis)

> [!IMPORTANT]
> **Hệ quả 1 — "Bẫy độ dài 10 ký tự" của ngưỡng ANLS $\ge 0.9$:**
> Hàm `values_match(p, g)` kiểm tra độ tương đồng chuỗi bằng công thức:
> $$\text{sim}(p, g) = 1 - \frac{\text{Levenshtein}(p, g)}{\max(|p|, |g|)} \ge 0.9 \iff \text{Levenshtein}(p, g) \le 0.1 \times \max(|p|, |g|)$$
> Với mọi chuỗi có độ dài $\max(|p|, |g|) \le 9$ ký tự (bao gồm hầu hết số lượng `"2"`, mã số `"00123"`, số tiền `"95,000 đ"` dài 8 ký tự, `"70,000 đ"` dài 8 ký tự), vế phải $< 1.0$. Nghĩa là **chỉ cần sai hoặc thiếu 1 ký tự duy nhất** (ví dụ mất dấu cách trước chữ `đ` thành `"95,000đ"`, hoặc đổi dấu phẩy thành dấu chấm `"95.000 đ"`), khoảng cách Levenshtein $= 1 \implies \text{sim} \le 8/9 = 0.8889 < 0.9 \implies$ **Mất trắng 100% điểm của trường đó (vừa chịu 1 FP vừa chịu 1 FN ở Phần 1)!**
> $\rightarrow$ **Thiết kế bắt buộc:** Tuyệt đối không viết hậu xử lý (post-processing) tự ý chuẩn hóa số tiền, ngày tháng hay xóa đơn vị tiền tệ. Mô hình phải học sao chép nguyên văn từng ký tự trên ảnh.

> [!WARNING]
> **Hệ quả 2 — Hành vi bất đối xứng đối với trường `null` trong `scorer.py` nội bộ (Đã kiểm chứng thực nghiệm):**
> Khi chạy trực tiếp hàm `score_part2_sample(gt, gt)` của BTC trên mẫu `golden_01_p2` (có 6 trường, trong đó `"ghi_chu": null`), điểm trả về là **`0.9091` ($10/11$)** chứ không phải `1.0`!
> - **Nguyên nhân trong code `scorer.py` (dòng 152–157):** Trong `_align_flatten(pred, gt)`, câu lệnh `if pred is not None: pf[prefix] = pred` bỏ qua mọi key có giá trị `None` khỏi từ điển dự đoán `pf` (`len(pk) = 5`), nhưng lại giữ key đó trong `gf` (`len(gk) = 6`) khi `pred is None`. Khi tính $F1_{\text{schema}}$ và $F1_{\text{pair}}$ ở Phần 2 bằng `set(pf.keys())` và `set(gf.keys())`, mẫu có $K$ trường khác `null` và $M$ trường bằng `null` bị giới hạn trần điểm lý thuyết ở $\frac{2K}{2K + M}$ trên bản `scorer.py` của notebook. Ngược lại ở Phần 1 (`score_part1_sample`), `gt` vs `gt` đạt chuẩn `1.0000`, còn bịa giá trị cho trường `null` bị phạt trực tiếp `fp += 1`.
> - **Hành động kỹ thuật:** (1) Tuyệt đối **không sửa `src/eval/scorer.py`** theo đúng `CONTRACTS.md`; (2) Ghi nhận trần điểm lý thuyết này để khi kiểm thử local không nhầm là lỗi parser; (3) Vẫn huấn luyện mô hình sinh đúng `"<key>": null` cho nhãn có ô trống theo Luật 6 (vì server chấm thực của BTC có thể đã vá điều kiện `pf` hoặc dùng để chấm độ tuân thủ Luật 6).

> [!TIP]
> **Hệ quả 3 — Cơ chế Hungarian Matching cho bảng (`List[Dict]`):**
> Với bảng biểu, `_align_flatten` dựng ma trận tương đồng `sim[i, j]` giữa từng dòng dự đoán `pl[i]` và dòng đáp án `gt[j]` dựa trên tỷ lệ số cột khớp `values_match` chia cho `max(len(ks), len(pr), 1)`.
> - Đảo thứ tự dòng không bị phạt dây chuyền.
> - Tuy nhiên, nếu **sai tên key cột** ở Phần 2 (ví dụ `don_gia` thay vì `don_gia_vnd`), `k in pr` sẽ sai cho toàn bộ các dòng của cột đó, kéo tụt đồng thời cả ma trận ghép cặp Hungarian lẫn $F1_{\text{schema}}$ và $F1_{\text{pair}}$ của mọi dòng trong bảng!

---

## 4. Phân Tích Chi Tiết 6 Golden Samples (`Hugging Face`)

Bộ dữ liệu [`danny2507/HoiThiKyThuatAI2026_VLM_OCR_golden_samples`](https://huggingface.co/datasets/danny2507/HoiThiKyThuatAI2026_VLM_OCR_golden_samples) gồm **6 bản ghi** được tạo từ **3 ảnh gốc** (`3 ảnh × 2 phần thi`).

### 4.1. Schema dữ liệu gốc trên Hugging Face (10 cột)
`sample_id`, `task`, `image`, `schema_json`, `ground_truth_json`, `domain`, `domain_group`, `difficulty` (`L1`, `L2`, `L3`), `source` (`synthetic`), `challenges` (`List[str]`).
*(Lưu ý: `CONTRACTS.md` của nhóm chuẩn hóa về 8 cột chuẩn khi lưu `.jsonl` nội bộ).*

### 4.2. Bảng mổ xẻ từng ảnh và cặp nhãn Ground Truth

| Ảnh gốc | Kích thước & Tỷ lệ (`W × H`) | Số Visual Tokens ước tính | Chủ đề (`domain` / `domain_group`) | Độ khó & Challenges | Đặc điểm thị giác & Bẫy quy tắc quan trọng |
|---|---|---|---|---|---|
| **`golden_01`**<br>(`p1`, `p2`) | `748 × 150` px<br>Tỷ lệ ngang dẹt `4.99 : 1`<br>(~0.11 MP) | • `Qwen2-VL` (bội 28): `756×140` $\rightarrow$ **135 tokens**<br>• `Qwen3-VL` (bội 32): `736×160` $\rightarrow$ **115 tokens** | `bien_nhan_dat_coc`<br>(`thuong_mai_hoa_don`) | `L1`<br>`["null_fields"]` | • Ảnh render sạch, khung viền đơn giản, bố cục 2 cột.<br>• Trường `Ghi chú: ....................` (dấu chấm lửng) $\rightarrow$ P2 bắt buộc ra `"ghi_chu": null`.<br>• P1 hỏi 5 trường: ánh xạ `Số tiền cọc` $\rightarrow$ `deposit_amount`, `Số phiếu` $\rightarrow$ `receipt_number`; 2 trường không tồn tại (`bank_swift_code`, `branch_code`) $\rightarrow$ `null`. P1 **không hỏi** `Ngày lập` nên model không được tự chèn thêm ngoài schema. |
| **`golden_02`**<br>(`p1`, `p2`) | `904 × 383` px<br>Tỷ lệ ngang `2.36 : 1`<br>(~0.35 MP) | • `Qwen2-VL`: `896×392` $\rightarrow$ **448 tokens**<br>• `Qwen3-VL`: `896×384` $\rightarrow$ **336 tokens** | `hop_dong_thue_nha`<br>(`hanh_chinh_phap_ly`) | `L2`<br>`["nested_duplicate_labels"]` | • Có biến dạng phối cảnh nhẹ (perspective skew trapezoid), nền xám có nhiễu hạt (grain), **watermark chữ nghiêng màu đỏ nhạt `BẢN SAO`** cắt ngang tiêu đề, **con dấu đỏ + chữ ký xanh** ở góc phải dưới, và chữ `Trang 1/1`.<br>• **Minh chứng Luật 3:** Góc trái trên là tên công ty + địa chỉ không nhãn $\rightarrow$ gộp thành `"header_info"` (nối 2 dòng bằng 1 dấu cách); góc phải trên cùng hàng có `MST: 0312345678` $\rightarrow$ tách riêng thành `"mst": "0312345678"`.<br>• **Minh chứng Luật 4 & 5:** Bỏ qua `BẢN SAO` và `Trang 1/1`. Hai khung `Bên A` và `Bên B` đặt cạnh nhau (2 cột song song) có nhãn trùng (`Họ và tên`, `SĐT`) $\rightarrow$ gom thành `"ben_a": {"ho_va_ten": ..., "sdt": ...}` và `"ben_b": {...}`. |
| **`golden_03`**<br>(`p1`, `p2`) | `534 × 368` px<br>Tỷ lệ `1.45 : 1`<br>(~0.20 MP) | • `Qwen2-VL`: `532×364` $\rightarrow$ **247 tokens**<br>• `Qwen3-VL`: `544×352` $\rightarrow$ **187 tokens** | `sieu_thi_in_nhiet`<br>(`thuong_mai_hoa_don`) | `L3`<br>`["table_extraction"]` | • Ảnh nghiêng nhẹ, nhiễu hạt ISO cao (sensor noise), viền nét đứt, **con dấu đỏ đè trực tiếp lên con số `25,000 đ` của dòng bảng thứ 2 và chữ `đối soát` ở dòng cuối**.<br>• **Minh chứng Luật 5 (Bảng có tiêu đề):** Dòng chữ đậm `Chi tiết hàng hóa` nằm ngay trên bảng 3 cột (`Tên hàng`, `SL`, `Thành tiền`) $\rightarrow$ trở thành key `"chi_tiet_hang_hoa": [{"ten_hang": ..., "sl": ..., "thanh_tien": ...}]`.<br>• **Phân biệt `footer_note` vs Slogan:** Câu chữ nghiêng cuối hóa đơn `"Quý khách vui lòng giữ hóa đơn để đối soát."` mang thông tin lưu ý giao dịch nên **được trích xuất** vào `"footer_note"` (khác với slogan cảm tính `"Cảm ơn quý khách!"` ở Slide 3 bị bỏ qua!). |

---

## 5. Ranh Giới Tri Thức: Những Gì Đã Biết vs Chưa Thể Kết Luận Từ Golden Samples

Vì tập Golden Samples chỉ có **6 mẫu (3 ảnh)** và mang nhãn `source: "synthetic"`, cần phân định rạch ròi giữa **Verified Facts** và **Information Gaps**:

### 5.1. Những gì ĐÃ KẾT LUẬN CHẮC CHẮN (Verified Facts)
1. **Phong cách ảnh của BTC:** Dữ liệu của BTC (ít nhất một phần lớn ở Phần 2 theo Slide 2: *"Dữ liệu là ảnh tổng hợp thuộc 30 chủ đề, có cả ảnh negative"*) được sinh tổng hợp từ HTML/CSS template rồi áp hiệu ứng giả lập chụp thực tế: perspective warp, slight rotation, Gaussian/ISO noise, con dấu đỏ bán trong suốt + chữ ký đè lên chữ, watermark nghiêng.
2. **Định dạng chuỗi JSON chuẩn:**
   - Giá trị số cũng được lưu dạng `string` trong cả Phần 1 lẫn Phần 2 (`"quantity": "2"`, `"sl": "2"`).
   - Khi nối nhiều dòng trong `header_info`, các dòng được nối bằng **một khoảng trắng đơn** (`"CÔNG TY TNHH BẤT ĐỘNG SẢN SÀI GÒN 120 Nguyễn Huệ, Q.1, TP.HCM"`).
   - Ở dữ liệu Golden Samples trên Hugging Face, ở Phần 2 cột `schema_json` là chuỗi rỗng `""` (trong `CONTRACTS.md` của nhóm quy ước lưu `null`). Code đọc dữ liệu phải xử lý an toàn cả `None` và `""`.

### 5.2. Những gì CHƯA THỂ KẾT LUẬN từ 6 mẫu (Assumptions & Open Gaps cần kiểm chứng)
1. **Danh sách đầy đủ 30 chủ đề (`domain`):** Mới biết chắc chắn 3 chủ đề (`bien_nhan_dat_coc`, `hop_dong_thue_nha`, `sieu_thi_in_nhiet`) và 2 nhóm lớn (`thuong_mai_hoa_don`, `hanh_chinh_phap_ly`). 27 chủ đề còn lại phải được nhóm ngoại suy có hệ thống (y tế, giáo dục, ngân hàng, vận tải/kho vận, nhân sự, bảo hiểm, biên lai thuế/điện/nước...).
2. **Quy ước đặt key khi bảng KHÔNG có tiêu đề đứng trước:** Trong `golden_03_p2`, bảng có tiêu đề `Chi tiết hàng hóa` $\rightarrow$ `chi_tiet_hang_hoa`. Nếu gặp hóa đơn mà bảng danh sách món hàng xuất hiện ngay lập tức không có dòng tiêu đề bảng, BTC quy ước đặt tên key là gì (`items`, `table`, `danh_sach`, hay `bang_1`)? $\rightarrow$ *Cần quy định nhất quán trong Guideline gán nhãn Phần 2 và kiểm chứng trên `dev_quick_50`.*
3. **Ranh giới giữa `footer_note` và Slogan bị loại bỏ:** `"Cảm ơn quý khách!"` bị bỏ qua (Slide 3), nhưng `"Quý khách vui lòng giữ hóa đơn để đối soát."` lại giữ trong `footer_note` (`golden_03_p2`). Quy tắc phân loại ngữ nghĩa chính xác ở vùng giáp ranh này (ví dụ: `"Hóa đơn chỉ có giá trị xuất trong ngày"`, `"Hẹn gặp lại quý khách"`) là một nguồn gây nhiễu $F1_{\text{schema}}$ cần đặc biệt lưu ý.
4. **Phân phối kích thước ảnh thật trên `dev_quick_50` và `Private Test`:** 3 ảnh Golden khá nhỏ (`534px` – `904px` chiều rộng), nhưng tài liệu A4 nhiều bảng (hợp đồng đầy đủ, bảng kê thuế) có thể lên tới `1200×1750` px hoặc ảnh chụp xoay ngang/ngược $90^\circ / 180^\circ / 270^\circ$ (như gợi ý trực tiếp trong phần mở đầu của Notebook BTC!).
5. **Nguyên văn User Prompt trên Server chấm:** Form nộp chỉ cho đội điền `System Prompt`. Nội dung chính xác của `User Prompt` mà Server BTC ghép vào Phần 1 và Phần 2 hiện đang là **Assumption** (giả định khớp với `user_prompt_template` trong Notebook BTC).

---

## 6. Nguyên Tắc Bất Khả Xâm Phạm Về Chống Rò Rỉ Dữ Liệu (Anti-Leakage Policy)

1. **Cấm đưa 6 Golden Samples vào tập `train`:** Notebook tutorial của BTC chạy `SFTTrainer` trên 6 mẫu Golden chỉ nhằm minh họa cú pháp code. Trong pipeline thực tế của đội, 6 mẫu Golden **chỉ được dùng làm Smoke Test & Neo kiểm định định dạng (Fixed Validation Anchor)**.
2. **Chia tập theo nhóm ảnh gốc (`Group Split by Base Image`), KHÔNG chia theo `sample_id`:** Vì 1 bức ảnh sinh ra 2 bản ghi (`_p1` và `_p2`), nếu bản ghi `_p2` nằm ở `train` mà bản ghi `_p1` của cùng bức ảnh nằm ở `val`, mô hình đã nhìn thấy toàn bộ mặt chữ của ảnh đó khi huấn luyện $\rightarrow$ điểm Validation bị ảo (Data Leakage). Mọi phép chia `train / val` bắt buộc gom theo `image_hash` / `base_document_id` và `template_id`.
