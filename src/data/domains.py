"""Đặc tả các chủ đề tài liệu (domain). Mỗi hàm `make_<domain>(rng)` trả về một `Doc`.

Thêm chủ đề mới: viết một hàm cùng chữ ký rồi đăng ký vào `DOMAINS` cuối file.
Nguyên tắc khi viết domain (để nhãn P2 đúng Hybrid Rulebook):
- Nhãn trong cùng một cấp không được trùng sau normalize_key (compiler sẽ báo lỗi).
- Mục trùng nhãn giữa 2 bên (Họ tên, SĐT...) phải đặt trong Group (Bên A/Bên B...).
- Bảng luôn có tiêu đề (v1 chưa sinh bảng không tiêu đề, xem OQ-04).
- Câu cảm ơn/slogan → noise.slogan (bị bỏ qua); câu lưu ý nghiệp vụ → footer_note.
- `distractors`: key P1 hợp lý cho domain nhưng KHÔNG xuất hiện trên ảnh.
"""
from __future__ import annotations

import datetime as dt
import random

from . import vi_gen as V
from .doc_ast import Column, Doc, Field, Group, Noise, Table

SLOGANS = ["Cảm ơn quý khách!", "Hẹn gặp lại quý khách!", "Chúc quý khách một ngày tốt lành!",
           "Cảm ơn và hẹn gặp lại!", "Xin cảm ơn!", "Chúc quý khách ngon miệng!"]
PAGE_FMTS = ["Trang 1/1", "Trang 1/2", "1/1", "Trang 1"]
WATERMARKS = ["BẢN SAO", "BẢN NHÁP", "COPY", "MẪU"]


def L(rng, *variants: str) -> str:
    """Chọn một biến thể nhãn."""
    return rng.choice(variants)


def maybe_empty(rng, value: str, p: float) -> str | None:
    return None if rng.random() < p else value


def noise(rng, slogan_p=0.4, page_p=0.35, wm_p=0.15) -> Noise:
    return Noise(slogan=rng.choice(SLOGANS) if rng.random() < slogan_p else None,
                 page_no=rng.choice(PAGE_FMTS) if rng.random() < page_p else None,
                 watermark=rng.choice(WATERMARKS) if rng.random() < wm_p else None)


def org_header(rng, name: str | None = None, mst_p=0.6, hotline_p=0.3):
    """Vùng đầu trang: tên + địa chỉ (không nhãn → header_info) và có thể có MST/Hotline có nhãn (Luật 3)."""
    lines = [name or V.company(rng)]
    if rng.random() < 0.85:
        lines.append(V.address(rng))
    fields = []
    if rng.random() < mst_p:
        fields.append(Field(L(rng, "MST", "Mã số thuế"), V.tax_code(rng), ("tax_code", "tax_id", "seller_tax_code", "mst"), zone="header"))
    if rng.random() < hotline_p:
        fields.append(Field(L(rng, "Hotline", "ĐT", "Điện thoại"), V.phone(rng), ("hotline", "phone", "contact_phone", "customer_phone"), zone="header"))
    return lines, fields


def line_items(rng, catalog: list[str], fmt: V.MoneyFmt, n=(2, 6), price=(5000, 300000), step=1000):
    names = rng.sample(catalog, min(rng.randint(*n), len(catalog)))
    rows, total = [], 0
    for nm in names:
        q = rng.choice([1, 1, 1, 2, 2, 3, 4, 5])
        p = V.money_amount(rng, *price, step=step)
        total += q * p
        rows.append((nm, q, p, q * p))
    return rows, total


P_WRONG_TOTAL = 0.5  # build.py đặt theo preset (v3: 0.3 — đa số giấy tờ thật có tổng đúng, D-017)


def printed_total(rng, total: int, step=1000, p_wrong=None) -> tuple[int, bool]:
    """Tổng in trên ảnh: đúng hoặc cố tình sai (để dạy is_total_valid). synth_v2: 50/50, độ lệch trải từ
    1 bước (khó thấy) tới 500 bước (lệch rõ) để model học được tín hiệu thay vì đoán (A1/E7)."""
    if rng.random() < (P_WRONG_TOTAL if p_wrong is None else p_wrong):
        for _ in range(5):
            delta = rng.choice([-1, 1]) * rng.choice([1, 2, 5, 10, 20, 50, 100, 200, 500]) * step
            wrong = max(step, total + delta)
            if wrong != total:
                return wrong, False
    return total, True


GROCERIES = ["Sữa tươi", "Bánh mì", "Nước suối", "Mì gói", "Trứng gà", "Cà phê sữa", "Trà xanh", "Bánh quy",
             "Dầu ăn", "Nước mắm", "Đường cát", "Gạo ST25", "Kẹo dẻo", "Sữa chua", "Nước ngọt", "Snack khoai tây",
             "Xúc xích", "Bột giặt", "Kem đánh răng", "Dầu gội", "Khăn giấy", "Táo Mỹ", "Chuối", "Thịt heo xay"]
DRINKS = ["Cà phê đen", "Cà phê sữa đá", "Bạc xỉu", "Trà đào cam sả", "Trà sữa trân châu", "Sinh tố bơ",
          "Nước cam ép", "Matcha latte", "Cappuccino", "Americano", "Trà tắc", "Soda chanh", "Bánh croissant"]
MATERIALS = ["Xi măng PCB40", "Thép phi 10", "Gạch ống 4 lỗ", "Cát xây dựng", "Đá 1x2", "Sơn nước nội thất",
             "Ống nhựa PVC 21", "Dây điện 2.5mm", "Tôn lạnh 0.4mm", "Keo dán gạch", "Bóng đèn LED 18W"]
MEDICINES = ["Paracetamol 500mg", "Amoxicillin 500mg", "Vitamin C 500mg", "Omeprazol 20mg", "Loratadin 10mg",
             "Cefuroxim 250mg", "Ibuprofen 400mg", "Berberin 100mg", "Smecta", "Oresol", "Metformin 500mg"]
SUBJECTS = ["Giải tích 1", "Đại số tuyến tính", "Vật lý 1", "Lập trình C++", "Cấu trúc dữ liệu và giải thuật",
            "Kiến trúc máy tính", "Hệ điều hành", "Mạng máy tính", "Xác suất thống kê", "Anh văn 2",
            "Triết học Mác - Lênin", "Cơ sở dữ liệu", "Toán rời rạc", "Kỹ thuật lập trình"]


# =========================================================== 1. Hóa đơn in nhiệt siêu thị / cà phê
def make_sieu_thi_in_nhiet(rng: random.Random) -> Doc:
    fmt, dfmt = V.MoneyFmt(rng), V.DateFmt(rng)
    kind = rng.choice(["SIÊU THỊ", "MINIMART", "CỬA HÀNG", "CÀ PHÊ"])
    catalog = DRINKS if kind == "CÀ PHÊ" else GROCERIES
    lines, hfields = org_header(rng, V.shop(rng, kind), mst_p=0.4, hotline_p=0.4)
    rows, total = line_items(rng, catalog, fmt, n=(2, 7), price=(5000, 120000))
    shown, valid = printed_total(rng, total)
    cols3 = rng.random() < 0.5
    columns = [Column(L(rng, "Tên hàng", "Mặt hàng", "Sản phẩm"), ("item_name", "product", "name")),
               Column(L(rng, "SL", "Số lượng"), ("quantity", "qty"))]
    if not cols3:
        columns.append(Column(L(rng, "Đơn giá", "Giá"), ("unit_price", "price")))
    columns.append(Column(L(rng, "Thành tiền", "T.Tiền", "Tiền"), ("amount", "line_total")))
    cell_unit = rng.random() < 0.4  # golden_03: ô bảng có đơn vị "70,000 đ"
    trows = [[n, str(q)] + ([] if cols3 else [fmt(p, unit=cell_unit)]) + [fmt(a, unit=cell_unit)] for n, q, p, a in rows]
    d = V.rand_date(rng)
    items = hfields + [
        Field(L(rng, "Số HĐ", "Số hóa đơn", "Mã HĐ"), V.code(rng, rng.choice(["", "HD", "00"]), 5), ("invoice_number", "receipt_no", "bill_number")),
        Field(L(rng, "Ngày", "Ngày bán", "Ngày GD"), dfmt(d), ("date", "invoice_date", "purchase_date")),
    ]
    if rng.random() < 0.6:
        items.append(Field(L(rng, "Thu ngân", "NV bán hàng", "Nhân viên"), V.person(rng), ("cashier", "staff_name")))
    items.append(Table(L(rng, "Chi tiết hàng hóa", "Danh sách mặt hàng", "Chi tiết đơn hàng"), ("items", "line_items", "products"), columns, trows))
    items.append(Field(L(rng, "Tổng cộng", "Tổng tiền", "Tổng thanh toán"), fmt(shown), ("total_amount", "total", "grand_total")))
    if rng.random() < 0.4:
        items.append(Field(L(rng, "Tiền khách đưa", "Khách trả"), fmt(shown + V.money_amount(rng, 0, 50000)), ("cash_received", "paid_amount")))
    if rng.random() < 0.35:
        items.append(Field("Ghi chú", None, ("note", "remarks")))
    footer = rng.choice([None, "Quý khách vui lòng giữ hóa đơn để đối soát.", "Hóa đơn chỉ có giá trị xuất trong ngày.",
                         "Hàng đã mua không được đổi trả.", "Vui lòng kiểm tra hàng trước khi rời quầy."])
    return Doc("sieu_thi_in_nhiet", rng.choice(["HÓA ĐƠN BÁN LẺ", "PHIẾU THANH TOÁN", "HÓA ĐƠN BÁN HÀNG", None]),
               lines, items, footer, noise(rng, slogan_p=0.6),
               distractors=["customer_tax_code", "payment_method", "discount_code", "loyalty_card_number", "branch_code", "vat_rate"],
               total_valid=valid, layout_hint="receipt")


# =========================================================== 2. Biên nhận đặt cọc
def make_bien_nhan_dat_coc(rng: random.Random) -> Doc:
    fmt, dfmt = V.MoneyFmt(rng), V.DateFmt(rng)
    amount = V.money_amount(rng, 500_000, 200_000_000, 100_000)
    items = [
        Field(L(rng, "Số phiếu", "Số biên nhận", "Mã phiếu"), V.code(rng, rng.choice(["BN-", "DC", "PC-"]), 4), ("receipt_number", "receipt_no")),
        Field(L(rng, "Ngày lập", "Ngày"), dfmt(V.rand_date(rng)), ("issue_date", "date")),
        Field(L(rng, "Người nộp tiền", "Họ tên người đặt cọc", "Bên đặt cọc"), V.person(rng), ("payer_name", "depositor_name")),
        Field(L(rng, "Số tiền cọc", "Số tiền đặt cọc"), fmt(amount), ("deposit_amount", "amount")),
    ]
    if rng.random() < 0.5:
        items.append(Field(L(rng, "Bằng chữ", "Viết bằng chữ"), V.amount_in_words(amount), ("amount_in_words",)))
    if rng.random() < 0.6:
        items.append(Field(L(rng, "Nội dung", "Lý do đặt cọc"), rng.choice(["Đặt cọc thuê căn hộ", "Đặt cọc mua xe", "Đặt cọc giữ chỗ tiệc cưới", "Đặt cọc thi công nội thất", "Đặt cọc mua đất"]), ("purpose", "description")))
    if rng.random() < 0.4:
        items.append(Field(L(rng, "SĐT liên hệ", "SĐT"), V.phone(rng), ("customer_phone", "phone", "payer_phone")))
    items.append(Field("Ghi chú", maybe_empty(rng, rng.choice(["Hoàn cọc nếu hủy trước 7 ngày", "Không hoàn cọc", "Thanh toán phần còn lại khi bàn giao"]), 0.6), ("note", "remarks")))
    lines, hf = (org_header(rng, mst_p=0.3) if rng.random() < 0.5 else ([], []))
    return Doc("bien_nhan_dat_coc", rng.choice(["BIÊN NHẬN ĐẶT CỌC", "PHIẾU ĐẶT CỌC", "GIẤY BIÊN NHẬN TIỀN CỌC"]),
               lines, hf + items, None, noise(rng, slogan_p=0.05),
               distractors=["bank_swift_code", "branch_code", "approver_name", "witness_name", "bank_account_number"])


# =========================================================== 3. Hợp đồng thuê nhà / mặt bằng
def party_labels(rng) -> dict:
    """Bộ nhãn dùng CHUNG cho các bên trong cùng tài liệu (thực tế 2 bên luôn cùng mẫu nhãn)."""
    return {"name": L(rng, "Họ và tên", "Họ tên", "Ông/Bà"), "id": L(rng, "CCCD", "Số CCCD", "CMND/CCCD"),
            "addr": L(rng, "Địa chỉ", "Thường trú"), "phone": L(rng, "SĐT", "Điện thoại"),
            "use_id": rng.random() < 0.7, "use_addr": rng.random() < 0.6}


def party(rng, label, sem, lb: dict):
    fs = [Field(lb["name"], V.person(rng), ("full_name", "name"))]
    if lb["use_id"]:
        fs.append(Field(lb["id"], V.id_card(rng), ("id_number", "citizen_id")))
    if lb["use_addr"]:
        fs.append(Field(lb["addr"], V.address(rng), ("address",)))
    fs.append(Field(lb["phone"], maybe_empty(rng, V.phone(rng), 0.15), ("phone", "phone_number")))
    return Group(label, sem, fs)


def make_hop_dong_thue_nha(rng: random.Random) -> Doc:
    fmt, dfmt = V.MoneyFmt(rng), V.DateFmt(rng)
    lines, hf = org_header(rng, mst_p=0.7) if rng.random() < 0.6 else ([], [])
    lb = party_labels(rng)
    up = rng.random() < 0.5
    gA = party(rng, "BÊN A" if up else "Bên A", ("ben_a", "party_a", "lessor"), lb)
    gB = party(rng, "BÊN B" if up else "Bên B", ("ben_b", "party_b", "lessee"), lb)
    start = V.rand_date(rng)
    items = hf + [
        Field(L(rng, "Số hợp đồng", "Số HĐ"), f"{rng.choice(['HD', 'GS', 'TN'])}-{rng.randint(1, 99):02d}-{start.year}", ("contract_number", "contract_no")),
        Field(L(rng, "Ngày ký", "Ngày lập"), dfmt(start), ("signing_date", "contract_date")),
        gA, gB,
        Field(L(rng, "Địa chỉ cho thuê", "Địa chỉ mặt bằng", "Tài sản thuê"), V.address(rng), ("property_address", "rental_address")),
        Field(L(rng, "Giá thuê", "Tiền thuê hằng tháng"), fmt(V.money_amount(rng, 3_000_000, 80_000_000, 500_000)), ("monthly_rent", "rent_amount")),
        Field(L(rng, "Tiền cọc", "Tiền đặt cọc"), maybe_empty(rng, fmt(V.money_amount(rng, 5_000_000, 150_000_000, 1_000_000)), 0.2), ("deposit_amount", "security_deposit")),
        Field(L(rng, "Thời hạn thuê", "Thời hạn"), f"{rng.choice([6, 12, 24, 36])} tháng", ("lease_term", "duration")),
    ]
    if rng.random() < 0.4:
        items.append(Field(L(rng, "Ngày bàn giao", "Ngày nhận nhà"), maybe_empty(rng, dfmt(start + dt.timedelta(days=rng.randint(1, 30))), 0.3), ("handover_date",)))
    return Doc("hop_dong_thue_nha", rng.choice(["HỢP ĐỒNG THUÊ MẶT BẰNG", "HỢP ĐỒNG THUÊ NHÀ", "HỢP ĐỒNG THUÊ NHÀ Ở"]),
               lines, items, rng.choice([None, "Hợp đồng được lập thành 02 bản, mỗi bên giữ 01 bản có giá trị như nhau."]),
               noise(rng, slogan_p=0.0, page_p=0.6, wm_p=0.3),
               distractors=["notary_office", "witness_name", "bank_account_number", "approver_name", "tax_code_b"],
               layout_hint="contract")


# =========================================================== 4. Hóa đơn GTGT
def make_hoa_don_gtgt(rng: random.Random) -> Doc:
    fmt, dfmt = V.MoneyFmt(rng), V.DateFmt(rng)
    rows, sub = line_items(rng, MATERIALS + GROCERIES[:6], fmt, n=(1, 5), price=(20000, 2000000))
    rate = rng.choice([8, 10, 5])
    vat = sub * rate // 100
    shown, valid = printed_total(rng, sub + vat)
    seller = Group(L(rng, "Đơn vị bán hàng", "Bên bán"), ("seller", "vendor"), [
        Field(L(rng, "Tên đơn vị", "Tên"), V.company(rng), ("name", "company_name")),
        Field("MST", V.tax_code(rng), ("tax_code",)),
        Field(L(rng, "Địa chỉ", "Đ/c"), V.address(rng), ("address",)),
    ])
    buyer = Group(L(rng, "Đơn vị mua hàng", "Bên mua"), ("buyer", "customer"), [
        Field(seller.fields[0].label, V.company(rng), ("name", "company_name")),
        Field("MST", maybe_empty(rng, V.tax_code(rng), 0.2), ("tax_code",)),
        Field(seller.fields[2].label, V.address(rng), ("address",)),
    ])
    cols = [Column("STT", ("no", "index")), Column(L(rng, "Tên hàng hóa, dịch vụ", "Tên hàng"), ("item_name", "description")),
            Column(L(rng, "SL", "Số lượng"), ("quantity",)), Column("Đơn giá", ("unit_price",)), Column("Thành tiền", ("amount",))]
    trows = [[str(i + 1), n, str(q), fmt(p, unit=False), fmt(a, unit=False)] for i, (n, q, p, a) in enumerate(rows)]
    items = [
        Field(L(rng, "Ký hiệu", "Ký hiệu HĐ"), f"1C{rng.randint(23, 26)}T{rng.choice('ABCDEFGHK')}{rng.choice('ABCDEFGHK')}", ("invoice_series", "serial")),
        Field(L(rng, "Số", "Số hóa đơn"), V.code(rng, "", 7), ("invoice_number",)),
        Field(L(rng, "Ngày", "Ngày lập"), dfmt(V.rand_date(rng)), ("invoice_date", "date")),
        seller, buyer,
        Table(L(rng, "Chi tiết hàng hóa", "Danh mục hàng hóa"), ("items", "line_items"), cols, trows),
        Field(L(rng, "Cộng tiền hàng", "Tiền hàng"), fmt(sub), ("subtotal", "net_amount")),
        Field(L(rng, "Thuế suất GTGT", "Thuế suất"), f"{rate}%", ("vat_rate", "tax_rate")),
        Field(L(rng, "Tiền thuế GTGT", "Tiền thuế"), fmt(vat), ("vat_amount", "tax_amount")),
        Field(L(rng, "Tổng cộng tiền thanh toán", "Tổng thanh toán"), fmt(shown), ("total_amount", "grand_total")),
    ]
    if rng.random() < 0.5:
        items.append(Field(L(rng, "Hình thức thanh toán", "HTTT"), rng.choice(["TM/CK", "Chuyển khoản", "Tiền mặt"]), ("payment_method",)))
    return Doc("hoa_don_gtgt", "HÓA ĐƠN GIÁ TRỊ GIA TĂNG", [], items,
               rng.choice([None, "Cần kiểm tra, đối chiếu khi lập, giao, nhận hóa đơn."]), noise(rng, slogan_p=0.0),
               distractors=["buyer_email", "bank_account_number", "discount_amount", "exchange_rate", "currency_code"],
               total_valid=valid)


# =========================================================== 5. Hợp đồng lao động
def make_hop_dong_lao_dong(rng: random.Random) -> Doc:
    fmt, dfmt = V.MoneyFmt(rng), V.DateFmt(rng)
    emp = Group(L(rng, "Người sử dụng lao động", "Bên A"), ("employer", "party_a"), [
        Field(L(rng, "Tên công ty", "Đơn vị"), V.company(rng), ("company_name", "name")),
        Field(L(rng, "Đại diện", "Người đại diện"), V.person(rng), ("representative",)),
        Field(L(rng, "Chức vụ"), rng.choice(["Giám đốc", "Tổng Giám đốc", "Trưởng phòng Nhân sự"]), ("position", "title")),
    ])
    wkr = Group("Người lao động" if emp.label.startswith("Người") else "Bên B", ("employee", "party_b"), [
        Field(L(rng, "Họ và tên", "Họ tên"), V.person(rng), ("full_name", "name")),
        Field(L(rng, "Ngày sinh"), dfmt(V.rand_date(rng, 1975, 2004)), ("date_of_birth", "dob")),
        Field(L(rng, "CCCD", "Số CCCD"), V.id_card(rng), ("id_number",)),
        Field(L(rng, "Chức vụ", "Vị trí"), rng.choice(["Nhân viên kinh doanh", "Kỹ sư phần mềm", "Kế toán viên", "Nhân viên kho", "Lập trình viên"]), ("position", "job_title")),
    ])
    items = [
        Field(L(rng, "Số", "Số hợp đồng"), f"{rng.randint(1, 999):03d}/{rng.randint(2023, 2026)}/HĐLĐ", ("contract_number",)),
        emp, wkr,
        Field(L(rng, "Loại hợp đồng"), rng.choice(["Xác định thời hạn 12 tháng", "Không xác định thời hạn", "Thử việc 2 tháng"]), ("contract_type",)),
        Field(L(rng, "Mức lương", "Lương cơ bản"), fmt(V.money_amount(rng, 5_000_000, 45_000_000, 500_000)), ("salary", "base_salary")),
        Field(L(rng, "Ngày bắt đầu", "Từ ngày"), dfmt(V.rand_date(rng)), ("start_date",)),
        Field(L(rng, "Địa điểm làm việc", "Nơi làm việc"), maybe_empty(rng, V.address(rng, 3), 0.2), ("work_location",)),
    ]
    return Doc("hop_dong_lao_dong", rng.choice(["HỢP ĐỒNG LAO ĐỘNG", "HỢP ĐỒNG THỬ VIỆC"]),
               rng.choice([[], ["CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM", "Độc lập - Tự do - Hạnh phúc"]]), items,
               None, noise(rng, slogan_p=0.0, page_p=0.5),
               distractors=["probation_period", "insurance_number", "bank_account_number", "witness_name"], layout_hint="contract")


# =========================================================== 6. Hóa đơn tiền điện
def make_hoa_don_tien_dien(rng: random.Random) -> Doc:
    fmt, dfmt = V.MoneyFmt(rng), V.DateFmt(rng)
    old = rng.randint(1000, 30000)
    kwh = rng.randint(40, 900)
    tiers = [(50, 1893), (50, 1956), (100, 2271), (100, 2860), (100, 3197), (10 ** 6, 3302)]
    rows, left, sub = [], kwh, 0
    for i, (cap, price) in enumerate(tiers):
        if left <= 0:
            break
        q = min(cap, left)
        rows.append([f"Bậc {i + 1}", str(q), fmt(price, unit=False), fmt(q * price, unit=False)])
        sub += q * price
        left -= q
    vat = sub * 8 // 100
    shown, valid = printed_total(rng, sub + vat, step=1)
    items = [
        Field(L(rng, "Mã khách hàng", "Mã KH"), f"PE{rng.randint(10 ** 10, 10 ** 11 - 1)}", ("customer_code", "customer_id")),
        Field(L(rng, "Tên khách hàng", "Khách hàng"), V.person(rng), ("customer_name",)),
        Field(L(rng, "Địa chỉ"), V.address(rng), ("address",)),
        Field(L(rng, "Kỳ hóa đơn", "Kỳ"), f"Tháng {rng.randint(1, 12):02d}/{rng.randint(2024, 2026)}", ("billing_period",)),
        Field(L(rng, "Chỉ số cũ"), str(old), ("previous_reading",)),
        Field(L(rng, "Chỉ số mới"), str(old + kwh), ("current_reading",)),
        Field(L(rng, "Điện năng tiêu thụ", "Sản lượng (kWh)"), str(kwh), ("consumption_kwh", "usage")),
        Table(L(rng, "Chi tiết tiền điện", "Bảng tính tiền điện"), ("tier_details", "billing_details"),
              [Column(L(rng, "Bậc", "Mức"), ("tier",)), Column(L(rng, "Sản lượng", "Số kWh"), ("kwh",)), Column("Đơn giá", ("unit_price",)), Column("Thành tiền", ("amount",))], rows),
        Field(L(rng, "Thuế GTGT (8%)", "Thuế GTGT"), fmt(vat), ("vat_amount",)),
        Field(L(rng, "Tổng cộng", "Tổng tiền thanh toán"), fmt(shown), ("total_amount",)),
    ]
    return Doc("hoa_don_tien_dien", rng.choice(["HÓA ĐƠN TIỀN ĐIỆN", "THÔNG BÁO TIỀN ĐIỆN"]),
               [rng.choice(["TỔNG CÔNG TY ĐIỆN LỰC TP. HỒ CHÍ MINH", "CÔNG TY ĐIỆN LỰC ĐÀ NẴNG", "CÔNG TY ĐIỆN LỰC HÀ NỘI"])],
               items, rng.choice([None, "Quý khách vui lòng thanh toán trước ngày 25 hằng tháng."]), noise(rng, slogan_p=0.1),
               distractors=["meter_serial", "due_date", "contract_number", "power_factor"], total_valid=valid)


# =========================================================== 7. Đơn thuốc
def make_don_thuoc(rng: random.Random) -> Doc:
    dfmt = V.DateFmt(rng)
    meds = rng.sample(MEDICINES, rng.randint(1, 5))
    rows = [[m, f"{rng.choice([6, 10, 14, 20, 30])} {rng.choice(['viên', 'gói'])}",
             rng.choice(["Ngày uống 2 lần, sau ăn", "Ngày uống 3 lần, mỗi lần 1 viên", "Uống khi sốt", "Sáng 1 viên, tối 1 viên"])] for m in meds]
    items = [
        Field(L(rng, "Họ tên bệnh nhân", "Họ tên", "Bệnh nhân"), V.person(rng), ("patient_name",)),
        Field(L(rng, "Tuổi", "Năm sinh"), str(rng.randint(1, 90)), ("age",)),
        Field(L(rng, "Giới tính"), rng.choice(["Nam", "Nữ"]), ("gender", "sex")),
        Field(L(rng, "Địa chỉ"), maybe_empty(rng, V.address(rng, 3), 0.2), ("address",)),
        Field(L(rng, "Chẩn đoán"), rng.choice(["Viêm họng cấp", "Cảm cúm", "Viêm dạ dày", "Viêm mũi dị ứng", "Rối loạn tiêu hóa", "Tăng huyết áp"]), ("diagnosis",)),
        Table(L(rng, "Thuốc điều trị", "Danh sách thuốc"), ("medications", "prescription_items"),
              [Column(L(rng, "Tên thuốc"), ("drug_name", "medicine")), Column(L(rng, "Số lượng", "SL"), ("quantity",)), Column(L(rng, "Cách dùng", "Hướng dẫn"), ("dosage", "usage_instruction"))], rows),
        Field(L(rng, "Bác sĩ điều trị", "Bác sĩ"), V.person(rng), ("doctor_name", "physician")),
        Field(L(rng, "Ngày khám", "Ngày"), dfmt(V.rand_date(rng)), ("visit_date", "date")),
    ]
    if rng.random() < 0.5:
        items.append(Field(L(rng, "Tái khám", "Hẹn tái khám"), maybe_empty(rng, dfmt(V.rand_date(rng)), 0.4), ("follow_up_date",)))
    return Doc("don_thuoc", "ĐƠN THUỐC", [rng.choice(["BỆNH VIỆN ĐA KHOA", "PHÒNG KHÁM ĐA KHOA", "TRUNG TÂM Y TẾ"]) + " " + rng.choice(V.CTY_TEN), V.address(rng)],
               items, rng.choice([None, "Khám lại xin mang theo đơn này.", "Kiêng rượu bia trong thời gian dùng thuốc."]),
               noise(rng, slogan_p=0.0), distractors=["insurance_number", "blood_type", "allergy", "room_number"])


# =========================================================== 8. Phiếu lương
def make_phieu_luong(rng: random.Random) -> Doc:
    fmt = V.MoneyFmt(rng)
    inc = [("Lương cơ bản", V.money_amount(rng, 5_000_000, 30_000_000, 100_000)), ("Phụ cấp ăn trưa", 730_000),
           ("Phụ cấp xăng xe", rng.choice([300_000, 500_000])), ("Thưởng KPI", V.money_amount(rng, 0, 5_000_000, 100_000))]
    inc = inc[:rng.randint(2, 4)]
    ded = [("BHXH (8%)", inc[0][1] * 8 // 100), ("BHYT (1.5%)", inc[0][1] * 15 // 1000), ("BHTN (1%)", inc[0][1] // 100)]
    gross = sum(a for _, a in inc)
    dsum = sum(a for _, a in ded)
    net_shown, valid = printed_total(rng, gross - dsum)
    items = [
        Field(L(rng, "Họ và tên", "Nhân viên"), V.person(rng), ("employee_name", "full_name")),
        Field(L(rng, "Mã NV", "Mã nhân viên"), V.code(rng, "NV", 4), ("employee_id",)),
        Field(L(rng, "Phòng ban", "Bộ phận"), rng.choice(["Kinh doanh", "Kỹ thuật", "Kế toán", "Hành chính - Nhân sự", "Kho vận"]), ("department",)),
        Field(L(rng, "Kỳ lương", "Tháng"), f"{rng.randint(1, 12):02d}/{rng.randint(2024, 2026)}", ("pay_period",)),
        Field(L(rng, "Ngày công thực tế", "Số ngày công"), str(rng.randint(18, 26)), ("working_days",)),
        Table(L(rng, "Các khoản thu nhập", "Thu nhập"), ("earnings", "income_items"), [Column(L(rng, "Khoản mục", "Nội dung"), ("item",)), Column(L(rng, "Số tiền"), ("amount",))],
              [[n, fmt(a, unit=False)] for n, a in inc]),
        Table(L(rng, "Các khoản khấu trừ", "Khấu trừ"), ("deductions",), [Column(L(rng, "Khoản mục", "Nội dung"), ("item",)), Column(L(rng, "Số tiền"), ("amount",))],
              [[n, fmt(a, unit=False)] for n, a in ded]),
        Field(L(rng, "Thực lĩnh", "Lương thực nhận"), fmt(net_shown), ("net_pay", "net_salary")),
    ]
    lines, hf = org_header(rng, mst_p=0.2)
    return Doc("phieu_luong", rng.choice(["PHIẾU LƯƠNG", "BẢNG LƯƠNG CÁ NHÂN"]), lines, hf + items, None, noise(rng, slogan_p=0.0),
               distractors=["bank_account_number", "tax_code", "overtime_hours", "personal_income_tax"], total_valid=valid)


# =========================================================== 9. Vận đơn chuyển phát
def make_van_don(rng: random.Random) -> Doc:
    fmt, dfmt = V.MoneyFmt(rng), V.DateFmt(rng)

    def side(label, sem):
        return Group(label, sem, [Field(L(rng, "Họ tên", "Tên"), V.person(rng), ("name", "full_name")),
                                  Field(L(rng, "SĐT", "Điện thoại"), V.phone(rng), ("phone",)),
                                  Field(L(rng, "Địa chỉ"), V.address(rng), ("address",))])
    s, r = side(L(rng, "Người gửi", "NGƯỜI GỬI"), ("sender",)), side("", ("receiver", "recipient"))
    r.label = "NGƯỜI NHẬN" if s.label.isupper() else "Người nhận"
    for a, b in zip(s.fields, r.fields):
        b.label = a.label
    items = [
        Field(L(rng, "Mã vận đơn", "Mã đơn hàng"), f"{rng.choice(['GHN', 'VTP', 'SPX', 'GHTK', 'JT'])}{rng.randint(10 ** 8, 10 ** 9 - 1)}", ("tracking_number", "waybill_number")),
        Field(L(rng, "Ngày gửi"), dfmt(V.rand_date(rng)), ("ship_date",)),
        s, r,
        Field(L(rng, "Nội dung hàng", "Hàng hóa"), rng.choice(["Quần áo", "Sách", "Điện thoại", "Mỹ phẩm", "Linh kiện điện tử", "Giày dép"]), ("package_content",)),
        Field(L(rng, "Khối lượng", "Trọng lượng"), f"{rng.randint(1, 300) / 10:g} kg", ("weight",)),
        Field(L(rng, "Tiền thu hộ", "COD"), maybe_empty(rng, fmt(V.money_amount(rng, 50_000, 5_000_000)), 0.3), ("cod_amount",)),
        Field(L(rng, "Cước phí", "Phí vận chuyển"), fmt(V.money_amount(rng, 15_000, 120_000)), ("shipping_fee",)),
    ]
    return Doc("van_don_chuyen_phat", rng.choice(["PHIẾU GỬI HÀNG", "VẬN ĐƠN", None]),
               [rng.choice(["GIAO HÀNG NHANH", "VIETTEL POST", "GIAO HÀNG TIẾT KIỆM", "J&T EXPRESS"]), "Hotline hỗ trợ 24/7"][:rng.randint(1, 2)],
               items, rng.choice([None, "Người nhận vui lòng kiểm tra hàng trước khi thanh toán."]), noise(rng, slogan_p=0.2),
               distractors=["insurance_fee", "delivery_date", "driver_name", "package_dimensions"])


# =========================================================== 10. Bảng điểm
def make_bang_diem(rng: random.Random) -> Doc:
    subs = rng.sample(SUBJECTS, rng.randint(3, 7))
    rows = []
    for i, s in enumerate(subs):
        g = round(rng.uniform(4.0, 10.0), 1)
        rows.append([str(i + 1), s, str(rng.choice([2, 3, 3, 4])), f"{g:.1f}"])
    items = [
        Field(L(rng, "Họ và tên", "Sinh viên"), V.person(rng), ("student_name", "full_name")),
        Field(L(rng, "MSSV", "Mã số sinh viên"), str(rng.randint(2010000, 2599999)), ("student_id",)),
        Field(L(rng, "Lớp"), f"{rng.choice(['MT', 'KH', 'CK', 'DD', 'QL'])}{rng.randint(20, 25)}{rng.choice(['KHM', 'KTM', 'CQ'])}{rng.randint(1, 9):02d}", ("class", "class_code")),
        Field(L(rng, "Khoa", "Ngành"), rng.choice(["Khoa học và Kỹ thuật Máy tính", "Điện - Điện tử", "Cơ khí", "Quản lý Công nghiệp", "Kỹ thuật Hóa học"]), ("faculty", "major")),
        Field(L(rng, "Học kỳ"), f"{rng.randint(1, 3)} / {rng.randint(2023, 2026)}-{rng.randint(2024, 2027)}", ("semester",)),
        Table(L(rng, "Kết quả học tập", "Bảng điểm chi tiết"), ("grades", "courses"),
              [Column("STT", ("no",)), Column(L(rng, "Tên môn học", "Môn học"), ("course_name", "subject")), Column(L(rng, "Tín chỉ", "Số TC"), ("credits",)), Column(L(rng, "Điểm", "Điểm tổng kết"), ("score", "grade"))], rows),
        Field(L(rng, "Điểm trung bình học kỳ", "ĐTB học kỳ"), f"{rng.uniform(5, 9.5):.2f}", ("gpa", "semester_gpa")),
        Field(L(rng, "Xếp loại"), maybe_empty(rng, rng.choice(["Giỏi", "Khá", "Trung bình", "Xuất sắc"]), 0.2), ("classification", "rank")),
    ]
    return Doc("bang_diem", rng.choice(["BẢNG ĐIỂM HỌC KỲ", "BẢNG KẾT QUẢ HỌC TẬP"]),
               [rng.choice(["TRƯỜNG ĐẠI HỌC BÁCH KHOA", "TRƯỜNG ĐẠI HỌC KINH TẾ", "TRƯỜNG ĐẠI HỌC KHOA HỌC TỰ NHIÊN"]) + " - " + rng.choice(["ĐHQG-HCM", "ĐHQG HÀ NỘI", "ĐẠI HỌC ĐÀ NẴNG"])],
               items, rng.choice([None, "Bảng điểm chỉ có giá trị khi có dấu xác nhận của Phòng Đào tạo."]), noise(rng, slogan_p=0.0),
               distractors=["date_of_birth", "cumulative_gpa", "advisor_name", "email"])


# =========================================================== 11. Phiếu thu / phiếu chi
def make_phieu_thu_chi(rng: random.Random) -> Doc:
    fmt, dfmt = V.MoneyFmt(rng), V.DateFmt(rng)
    thu = rng.random() < 0.6
    amount = V.money_amount(rng, 100_000, 90_000_000, 10_000)
    lines, hf = org_header(rng, mst_p=0.4)
    items = hf + [
        Field("Số", f"{'PT' if thu else 'PC'}{rng.randint(1, 9999):04d}", ("voucher_number", "document_number")),
        Field("Ngày", dfmt(V.rand_date(rng)), ("date", "voucher_date")),
        Field(L(rng, "Họ tên người nộp tiền", "Người nộp") if thu else L(rng, "Họ tên người nhận tiền", "Người nhận"), V.person(rng), ("payer_name",) if thu else ("payee_name", "receiver_name")),
        Field("Địa chỉ", maybe_empty(rng, V.address(rng, 2), 0.3), ("address",)),
        Field(L(rng, "Lý do nộp", "Lý do thu") if thu else L(rng, "Lý do chi"), rng.choice(["Thu tiền bán hàng", "Thanh toán tiền điện tháng", "Tạm ứng công tác phí", "Thu tiền đặt cọc", "Chi mua văn phòng phẩm"]), ("reason", "description")),
        Field("Số tiền", fmt(amount), ("amount",)),
        Field(L(rng, "Viết bằng chữ", "Bằng chữ"), V.amount_in_words(amount), ("amount_in_words",)),
        Field(L(rng, "Kèm theo", "Chứng từ kèm theo"), maybe_empty(rng, f"{rng.randint(1, 5):02d} chứng từ gốc", 0.5), ("attachments",)),
    ]
    return Doc("phieu_thu_chi", "PHIẾU THU" if thu else "PHIẾU CHI", lines, items, None, noise(rng, slogan_p=0.0),
               distractors=["approver_name", "bank_account_number", "debit_account", "credit_account"])


# =========================================================== 12. Phiếu xuất kho
def make_phieu_xuat_kho(rng: random.Random) -> Doc:
    fmt, dfmt = V.MoneyFmt(rng), V.DateFmt(rng)
    rows, total = line_items(rng, MATERIALS, fmt, n=(2, 6), price=(10000, 900000))
    shown, valid = printed_total(rng, total)
    lines, hf = org_header(rng, mst_p=0.5)
    items = hf + [
        Field("Số", f"{rng.choice(['PX', 'XK'])}{rng.randint(1, 999):03d}/{rng.randint(23, 26)}", ("document_number", "voucher_number")),
        Field("Ngày", dfmt(V.rand_date(rng)), ("date",)),
        Field(L(rng, "Họ tên người nhận hàng", "Người nhận hàng"), V.person(rng), ("receiver_name",)),
        Field(L(rng, "Lý do xuất kho", "Lý do xuất"), rng.choice(["Xuất bán", "Xuất cho công trình", "Xuất chuyển kho", "Xuất sử dụng nội bộ"]), ("reason",)),
        Field(L(rng, "Xuất tại kho", "Kho"), rng.choice(["Kho tổng", "Kho số 1", "Kho Bình Dương", "Kho vật tư"]), ("warehouse",)),
        Table(L(rng, "Danh sách vật tư", "Chi tiết xuất kho"), ("items", "materials"),
              [Column("STT", ("no",)), Column(L(rng, "Tên vật tư", "Tên hàng"), ("item_name",)), Column(L(rng, "ĐVT", "Đơn vị tính"), ("unit",)),
               Column(L(rng, "Số lượng", "SL"), ("quantity",)), Column("Đơn giá", ("unit_price",)), Column("Thành tiền", ("amount",))],
              [[str(i + 1), n, rng.choice(["bao", "cây", "m", "kg", "thùng", "cái"]), str(q), fmt(p, unit=False), fmt(a, unit=False)] for i, (n, q, p, a) in enumerate(rows)]),
        Field(L(rng, "Tổng cộng", "Cộng"), fmt(shown), ("total_amount", "total")),
    ]
    return Doc("phieu_xuat_kho", "PHIẾU XUẤT KHO", lines, items, None, noise(rng, slogan_p=0.0),
               distractors=["approver_name", "vehicle_number", "contract_number", "delivery_address"], total_valid=valid)


DOMAINS = {
    "sieu_thi_in_nhiet": make_sieu_thi_in_nhiet,
    "bien_nhan_dat_coc": make_bien_nhan_dat_coc,
    "hop_dong_thue_nha": make_hop_dong_thue_nha,
    "hoa_don_gtgt": make_hoa_don_gtgt,
    "hop_dong_lao_dong": make_hop_dong_lao_dong,
    "hoa_don_tien_dien": make_hoa_don_tien_dien,
    "don_thuoc": make_don_thuoc,
    "phieu_luong": make_phieu_luong,
    "van_don_chuyen_phat": make_van_don,
    "bang_diem": make_bang_diem,
    "phieu_thu_chi": make_phieu_thu_chi,
    "phieu_xuat_kho": make_phieu_xuat_kho,
}


EMPTY_POOL = [("Ghi chú", ("note", "remarks")), ("Email", ("email",)), ("Fax", ("fax",)),
              ("Người duyệt", ("approver_name",)), ("Số tài khoản", ("bank_account_number",)),
              ("Ngày cấp", ("issue_date",)), ("Mã giới thiệu", ("referral_code",)), ("Ghi chú khác", ("other_notes",))]


def inject_empty_field(doc: Doc, rng: random.Random, p: float = 0.35) -> Doc:
    """Đảm bảo ~35% tài liệu có ít nhất một nhãn có mặt nhưng ô trống (Luật 6 → null)."""
    if any(f.value is None for f in doc.all_fields()) or rng.random() >= p:
        return doc
    from src.data.compile import normalize_key
    used = {normalize_key(f.label) for f in doc.items if isinstance(f, Field)}
    cands = [(lb, sem) for lb, sem in EMPTY_POOL if normalize_key(lb) not in used]
    if not cands:
        return doc
    lb, sem = rng.choice(cands)
    # chèn ngay sau trường thường cuối cùng (trước bảng/nhóm cuối nếu có)
    pos = max((i for i, it in enumerate(doc.items) if isinstance(it, Field) and it.zone == "body"), default=len(doc.items) - 1) + 1
    doc.items.insert(pos, Field(lb, None, sem))
    doc.distractors = [d for d in doc.distractors if (d if isinstance(d, str) else d[0]) not in (sem if isinstance(sem, tuple) else (sem,))]
    return doc


# Domain bổ sung cho synth_v3 (D-017). Import ở cuối file vì domains_v3 dùng helper định nghĩa phía trên.
from .domains_v3 import NEW_DOMAINS  # noqa: E402

DOMAINS.update(NEW_DOMAINS)

# synth_v4 (D-018): 5 họ chủ đề theo phong cách bộ sinh đề của BTC (5 gói chung kết)
from .domains_v4 import NEW_DOMAINS as V4_DOMAINS  # noqa: E402

DOMAINS.update(V4_DOMAINS)
