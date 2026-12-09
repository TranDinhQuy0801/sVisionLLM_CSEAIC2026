# Phiếu công việc: Long (Domain mới cho synth_v2)

> **Đọc trước:** [`STATUS.md`](STATUS.md) (vì sao việc này là ưu tiên số 1) · `src/data/domains.py` (12 domain mẫu) · `src/data/doc_ast.py` · `docs/baseline/pipeline/05.1_DATA_PREPARATION.md` §3.2 (taxonomy 30 chủ đề).
>
> **Mục tiêu:** model v1 chịu được hầu hết nhiễu ảnh nhưng vẫn mất ~13 điểm trên đề thật → nhiều khả năng đề có **loại giấy tờ và cách đặt nhãn mà ta chưa sinh**. Việc của Long là mở rộng độ phủ: thêm domain mới, và mỗi trường có nhiều cách viết nhãn như ngoài đời.
>
> **Thể lệ:** nội dung (danh sách tên hàng, lý do, tên thuốc, câu lưu ý…) Long **tự viết hoặc lấy từ giấy tờ thật**, không dùng ChatGPT/Claude/Gemini để sinh.

---

## 1. Hạn và số lượng

| Đợt | Hạn | Số domain | Ghi chú |
|---|---|---|---|
| **Đợt 1** | **10/12, 09:00** | ≥ 5 | Mỗi domain một PR nhỏ hoặc gộp 1 PR, Quý merge ngay |
| **Đợt 2** | **10/12, 12:00** | thêm 4–8 | Sau 12:00 Quý sinh dữ liệu và train, domain đến muộn không kịp dùng |

Chất lượng hơn số lượng: 8 domain nhãn đúng, đa dạng còn hơn 15 domain sơ sài. Ước tính 20–30 phút/domain sau khi quen.

## 2. Danh sách domain, theo thứ tự ưu tiên

18 chủ đề chưa có trong taxonomy 30. Ưu tiên theo (a) khả năng xuất hiện trong đề, (b) cấu trúc khác với 12 domain đã có.

| # | Tên hàm / key `DOMAINS` | Cấu trúc đặc trưng cần có |
|---|---|---|
| 1 | `bao_gia_don_hang` (Báo giá / Đơn đặt hàng) | Đầu trang công ty + MST; bên mua (Group); bảng hàng hóa; tổng, VAT, `total_valid`; hiệu lực báo giá ở `footer_note` |
| 2 | `uy_nhiem_chi` (Ủy nhiệm chi / Giấy nộp tiền) | 2 Group "Đơn vị trả tiền" / "Đơn vị nhận tiền", mỗi bên: tên, số tài khoản (`V.bank_account`), ngân hàng; số tiền + bằng chữ; nội dung |
| 3 | `ket_qua_xet_nghiem` (Phiếu kết quả xét nghiệm) | Thông tin bệnh nhân; bảng cột *Tên xét nghiệm / Kết quả / Đơn vị / Trị số tham chiếu*; bác sĩ chỉ định |
| 4 | `hoa_don_nuoc_vien_thong` | Mã khách hàng, kỳ hóa đơn, chỉ số cũ/mới hoặc gói cước, bảng bậc giá, tổng, `total_valid` |
| 5 | `bien_ban_ban_giao` (Biên bản bàn giao / nghiệm thu) | Bên giao / Bên nhận (Group, dùng chung bộ nhãn như `party_labels`), bảng tài sản (tên, số lượng, tình trạng), địa điểm, thời gian |
| 6 | `giay_uy_quyen` (Giấy ủy quyền / giới thiệu) | Bên ủy quyền / Bên được ủy quyền (Group, CCCD, địa chỉ), nội dung, thời hạn. Gần như không có bảng |
| 7 | `ve_xe_may_bay` (Vé xe khách / tàu / boarding pass) | Bố cục nhỏ gọn, nhiều trường ngắn: hành khách, mã đặt chỗ, chuyến, ghế, giờ đi, ga/bến đi–đến, giá vé |
| 8 | `hoa_don_khach_san` | Khách, ngày nhận/trả phòng, số đêm, bảng dịch vụ (phòng, minibar, giặt ủi), tổng, `total_valid` |
| 9 | `bien_lai_hoc_phi` | Sinh viên (MSSV, lớp, khoa), học kỳ, bảng môn/khoản thu, tổng, hình thức nộp |
| 10 | `phieu_bao_hanh_sua_chua` | Khách hàng, thiết bị, số serial/IMEI, tình trạng lỗi, ngày hẹn trả, phí dự kiến; ô trống nhiều |
| 11 | `bang_cham_cong` | Bảng rộng (nhiều cột ngày hoặc cột tổng hợp), tên nhân viên, bộ phận, tháng |
| 12 | `bang_ke_vien_phi` | Bệnh nhân, mã BHYT, bảng dịch vụ (số lượng, đơn giá, BHYT chi trả, người bệnh trả) |
| 13 | `giay_ra_vien_hen_tai_kham` | Bệnh nhân, chẩn đoán, ngày vào/ra, ngày hẹn tái khám, lời dặn (`footer_note`) |
| 14 | `sao_ke_tai_khoan` | Chủ TK, số TK, kỳ sao kê; bảng giao dịch (ngày, nội dung, ghi nợ, ghi có, số dư) |
| 15 | `phi_chung_cu_gui_xe` | Căn hộ, cư dân, tháng; bảng phí (quản lý, gửi xe, nước) |
| 16 | `giay_xac_nhan_sinh_vien` | Văn bản hành chính: quốc hiệu (header), số văn bản, họ tên, ngày sinh, MSSV, khóa, mục đích |
| 17 | `quyet_dinh_thong_bao` | Quốc hiệu, số quyết định, căn cứ (văn bản dài), điều khoản; ít trường có nhãn |
| 18 | `yeu_cau_boi_thuong_bao_hiem` | Người được bảo hiểm, số hợp đồng/thẻ, sự kiện, bảng chi phí yêu cầu |

Đợt 1 nên lấy #1–#5 (mỗi cái một kiểu cấu trúc khác nhau).

## 3. Cách viết một domain

Mở `src/data/domains.py`, copy domain gần nhất làm khung (vd `make_phieu_xuat_kho` cho tài liệu có bảng, `make_hop_dong_thue_nha` cho tài liệu 2 bên).

```python
# =========================================================== 13. Báo giá / Đơn đặt hàng
def make_bao_gia_don_hang(rng: random.Random) -> Doc:
    fmt, dfmt = V.MoneyFmt(rng), V.DateFmt(rng)          # 1 kiểu tiền / ngày thống nhất trong cả tài liệu
    rows, total = line_items(rng, MY_CATALOG, fmt, n=(2, 8), price=(50_000, 5_000_000))
    shown, valid = printed_total(rng, total)              # tổng in trên ảnh: đúng hoặc sai 50/50 → is_total_valid
    lines, hf = org_header(rng, mst_p=0.7)                # tên + địa chỉ không nhãn → header_info; MST có nhãn → key riêng
    items = hf + [
        Field(L(rng, "Số báo giá", "Mã báo giá", "Số"), V.code(rng, "BG", 4), ("quote_number", "document_number")),
        Field(L(rng, "Ngày báo giá", "Ngày lập", "Ngày"), dfmt(V.rand_date(rng)), ("quote_date", "date")),
        Group(L(rng, "Kính gửi", "Khách hàng"), ("customer", "buyer"), [
            Field(L(rng, "Tên công ty", "Đơn vị"), V.company(rng), ("name", "company_name")),
            Field(L(rng, "Người liên hệ", "Người nhận"), V.person(rng), ("contact_name",)),
            Field(L(rng, "Điện thoại", "SĐT"), maybe_empty(rng, V.phone(rng), 0.2), ("phone",)),
        ]),
        Table(L(rng, "Bảng báo giá", "Chi tiết hàng hóa"), ("items", "products"), [...cột...], [...dòng...]),
        Field(L(rng, "Tổng cộng", "Tổng tiền"), fmt(shown), ("total_amount", "total")),
    ]
    return Doc("bao_gia_don_hang", rng.choice(["BẢNG BÁO GIÁ", "BÁO GIÁ", "ĐƠN ĐẶT HÀNG"]), lines, items,
               footer_note=rng.choice(["Báo giá có hiệu lực trong 15 ngày.", "Giá đã bao gồm VAT 10%."]),
               noise=noise(rng, slogan_p=0.1),
               distractors=["approver_name", "bank_swift_code", "delivery_address"], total_valid=valid)
```
Cuối file, thêm vào `DOMAINS`: `"bao_gia_don_hang": make_bao_gia_don_hang,`.

### Quy tắc bắt buộc (sai là nhãn sai, model học sai)

| # | Quy tắc | Vì sao |
|---|---|---|
| 1 | Mỗi trường có **2–4 cách viết nhãn** qua `L(rng, ...)` (vd "Số điện thoại" / "SĐT" / "Điện thoại liên hệ" / "Tel") | Đây là lý do chính của việc này: dạy model **đọc nhãn**, không học thuộc key |
| 2 | Trong **cùng một cấp**, không có 2 nhãn trùng nhau sau `normalize_key` (vd "Điện thoại" ở đầu trang và "Điện thoại" ở thân bài). Kiểm nhanh: `python -m src.data.real_val key "Nhãn A" "Nhãn B"` | Trùng key → bản ghi bị loại (`label_error` trong `rejected.jsonl`) |
| 3 | Trường lặp giữa 2 bên (Họ tên, SĐT của Bên A và Bên B) **phải nằm trong `Group`**, 2 bên dùng **chung bộ nhãn** (xem `party_labels`) | Luật Hybrid Rulebook: lồng theo bên |
| 4 | Không đặt nhãn trùng 3 key tự do: "Tiêu đề", "Header", "Footer note"… (`document_title`, `header_info`, `footer_note`) | Compiler báo lỗi |
| 5 | Dòng không nhãn ở đầu trang (tên đơn vị, địa chỉ, quốc hiệu) → `lines` (thành `header_info`). Thông tin **có nhãn** ở đầu trang (MST, Hotline) → `Field(..., zone="header")` | Luật 3: có nhãn thắng không nhãn |
| 6 | Câu cảm ơn, slogan → `noise(...)` (bị bỏ qua). Câu lưu ý nghiệp vụ ("Hóa đơn chỉ xuất trong ngày") → `footer_note` | Luật 4 |
| 7 | Bảng **luôn có tiêu đề** (`Table(title, ...)`); tên cột không trùng nhau sau `normalize_key` | Tiêu đề bảng thành key chứa list |
| 8 | Có ô trống thật: `maybe_empty(rng, value, p)` cho 1–3 trường hay bỏ trống (Ghi chú, Email, Fax, Ngày cấp…) | Kỷ luật null |
| 9 | Có phép cộng (tổng các dòng) → dùng `printed_total` và truyền `total_valid=valid` vào `Doc` | Dạy `is_total_valid` |
| 10 | `sem` của Field/Group/Column là **key P1 tiếng Anh**, nên cho 2–3 từ đồng nghĩa: `("customer_name", "buyer_name")` | Schema P1 của BTC dùng key tiếng Anh đa dạng |
| 11 | `distractors`: 3–5 key P1 **hợp lý cho chủ đề nhưng không có trên ảnh** (vd `"bank_swift_code"`, `"approver_name"`) | Dạy trả `null` cho trường không tồn tại |
| 12 | Mọi giá trị là **chuỗi đúng như in trên ảnh** (số tiền đã format, ngày đã format) | Nhãn = chữ trên ảnh, sai 1 ký tự là mất điểm |
| 13 | `layout_hint`: `"receipt"` (khổ hẹp), `"contract"` (văn bản dài), mặc định `"form"` | Renderer chọn khổ giấy, font phù hợp |

**Helper có sẵn** (`src/data/vi_gen.py`, gọi qua `V.`): `person`, `address`, `street_address`, `company`, `shop`, `phone`, `tax_code`, `id_card`, `bank_account`, `code(prefix, digits)`, `email`, `money_amount`, `rand_date`, `rand_time`, `amount_in_words`, `MoneyFmt`, `DateFmt`, `maybe_upper`. Trong `domains.py`: `L`, `maybe_empty`, `noise`, `org_header`, `line_items`, `printed_total`, `party_labels`, `party`.
Danh sách nội dung mới (tên xét nghiệm, dịch vụ khách sạn…) đặt thành hằng số viết hoa đầu file, như `GROCERIES`, `MATERIALS`.

## 4. Tự kiểm trước khi gửi PR

```bash
git checkout -b long/domains-dot1
# Sinh thử 10 ảnh mỗi domain mới vào thư mục NHÁP (không đụng data/synth_*, data/splits)
python -m src.data.build --out data/try_long --domains bao_gia_don_hang uy_nhiem_chi \
  --n-train 10 --n-val 0 --seed 1 --preset v2 --overwrite
python -m src.data.qc data/try_long/records.jsonl      # phải PASS
cat data/try_long/rejected.jsonl                        # phải rỗng hoặc gần rỗng
open data/try_long/images/                              # tự xem bằng mắt
```

Checklist cho **mỗi** domain:
- [ ] QC PASS; `rejected.jsonl` không có `label_error` (nếu có: đọc lý do, sửa nhãn trùng).
- [ ] Xem ≥ 5 ảnh: chữ không tràn, không đè nhau, bảng đủ cột, trông giống giấy tờ thật.
- [ ] Mở 2 bản ghi P2 trong `records.jsonl`: key đúng là nhãn trên ảnh sau `normalize_key`, Bên A/B lồng đúng, ô trống là `null`.
- [ ] Chạy 2 seed khác nhau thấy nhãn thay đổi (rule 1 có hiệu lực).
- [ ] `--preset v2` không lỗi (bảng dài, đổi nhãn, che cục bộ đều chạy qua domain mới).

PR: tiêu đề `domains: <danh sách>`, mô tả kèm 2–3 ảnh mẫu + dòng kết quả QC. Gửi Quý review và merge.

## 5. Nếu còn thời gian (sau 12:00)
- Soi lỗi E3 ở `bien_nhan_dat_coc` (OPEN_ISSUES A2): mở `outputs/scores/*run1_final*.json` → `worst_samples` → xem key nào model sinh sai.
- Thêm cách viết nhãn cho 12 domain cũ (nhiều trường mới có 1 cách viết).
- Giúp Thọ gán nhãn REAL_VAL hoặc kiểm chéo nhãn (mục R1.5 trong `THO.md`).
