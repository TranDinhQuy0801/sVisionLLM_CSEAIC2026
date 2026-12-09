"""10 domain bổ sung cho synth_v3 (D-017). Cùng quy ước với `domains.py`; được gộp vào `DOMAINS` ở cuối file đó.

Ưu tiên các cấu trúc v1/v2 chưa gặp: hai bên có tài khoản ngân hàng, bảng chỉ số y tế, vé (nhiều trường ngắn,
hay dùng bố cục nhãn-trên-giá-trị), biên lai chuyển khoản kiểu app, biên bản hai bên + bảng tài sản.
Mỗi trường có 2–4 cách viết nhãn (dạy đọc nhãn thay vì học thuộc key).
"""
from __future__ import annotations

import random

from . import vi_gen as V
from .doc_ast import Column, Doc, Field, Group, Table
from .domains import L, line_items, maybe_empty, noise, org_header, party, party_labels, printed_total

BANKS = ["Vietcombank", "VietinBank", "BIDV", "Agribank", "Techcombank", "MB Bank", "ACB", "VPBank", "Sacombank",
         "TPBank", "HDBank", "SHB", "VIB", "OCB", "SeABank"]
BANK_BRANCH = ["CN Sài Gòn", "CN Hà Nội", "CN Đà Nẵng", "CN Thủ Đức", "CN Ba Đình", "CN Cần Thơ", "CN Hải Phòng"]
PRODUCTS = ["Máy in laser A4", "Màn hình 24 inch", "Bàn phím cơ", "Chuột không dây", "Ổ cứng SSD 512GB", "Router Wi-Fi 6",
            "Bộ lưu điện UPS", "Camera IP", "Loa hội nghị", "Máy chiếu", "Giấy in A4 (ram)", "Mực in HP 85A",
            "Ghế văn phòng", "Bàn làm việc 1m2", "Tủ hồ sơ sắt", "Điều hòa 12000BTU", "Máy lọc nước"]
LAB_TESTS = [("Glucose", "mmol/L", (3.9, 6.4)), ("Cholesterol toàn phần", "mmol/L", (3.9, 5.2)), ("Triglycerid", "mmol/L", (0.46, 1.88)),
             ("HDL-C", "mmol/L", (0.9, 2.0)), ("LDL-C", "mmol/L", (0.0, 3.4)), ("Ure", "mmol/L", (2.5, 7.5)),
             ("Creatinin", "µmol/L", (62, 120)), ("AST (GOT)", "U/L", (0, 40)), ("ALT (GPT)", "U/L", (0, 40)),
             ("Acid uric", "µmol/L", (180, 420)), ("HbA1c", "%", (4.0, 6.0)), ("Hồng cầu (RBC)", "T/L", (3.8, 5.5)),
             ("Bạch cầu (WBC)", "G/L", (4.0, 10.0)), ("Tiểu cầu (PLT)", "G/L", (150, 400)), ("Hemoglobin", "g/L", (120, 160))]
HOTEL_SERVICES = [("Tiền phòng Deluxe", 1_200_000), ("Tiền phòng Superior", 850_000), ("Ăn sáng buffet", 180_000),
                  ("Minibar", 95_000), ("Giặt ủi", 120_000), ("Đưa đón sân bay", 350_000), ("Spa 60 phút", 450_000),
                  ("Phụ thu trả phòng muộn", 300_000), ("Nước suối", 20_000)]
TUITION_ITEMS = [("Học phí học kỳ", (8_000_000, 25_000_000)), ("Bảo hiểm y tế sinh viên", (680_000, 680_000)),
                 ("Phí ký túc xá", (1_500_000, 4_000_000)), ("Lệ phí thi lại", (150_000, 300_000)),
                 ("Phí giáo trình", (200_000, 600_000)), ("Phí thẻ sinh viên", (50_000, 50_000))]
DEVICES = ["iPhone 13", "Samsung Galaxy A54", "Laptop Dell Inspiron 15", "MacBook Air M2", "Tủ lạnh Toshiba 180L",
           "Máy giặt LG 9kg", "Tivi Sony 55 inch", "Xe máy Honda Vision", "Nồi cơm điện Sharp", "Máy lạnh Daikin 1HP"]
FAULTS = ["Không lên nguồn", "Màn hình bị sọc", "Pin chai, sạc không vào", "Kêu to khi vận hành", "Không làm lạnh",
          "Rò nước", "Hỏng loa", "Bàn phím liệt một số phím", "Lỗi mainboard"]
ASSETS = ["Máy tính xách tay", "Màn hình", "Bàn làm việc", "Ghế xoay", "Điện thoại bàn", "Tủ tài liệu", "Máy in",
          "Chìa khóa phòng", "Thẻ ra vào", "Bộ tài liệu hướng dẫn"]
CITIES = ["TP. Hồ Chí Minh", "Hà Nội", "Đà Nẵng", "Nha Trang", "Đà Lạt", "Cần Thơ", "Huế", "Hải Phòng", "Vinh", "Quy Nhơn"]
AIRPORTS = [("SGN", "Tân Sơn Nhất"), ("HAN", "Nội Bài"), ("DAD", "Đà Nẵng"), ("CXR", "Cam Ranh"), ("PQC", "Phú Quốc"),
            ("HUI", "Phú Bài"), ("VCA", "Cần Thơ"), ("HPH", "Cát Bi")]


def account_labels(rng) -> dict:
    """Bộ nhãn dùng CHUNG cho các bên trong cùng chứng từ ngân hàng (thực tế hai bên luôn cùng mẫu)."""
    return {"name": L(rng, "Tên tài khoản", "Chủ tài khoản", "Tên đơn vị"), "acc": L(rng, "Số tài khoản", "Số TK", "Tài khoản"),
            "bank": L(rng, "Tại ngân hàng", "Ngân hàng")}


def _account(rng, lb, sem, al: dict):
    """Một bên trong giao dịch ngân hàng: tên + số TK + ngân hàng (Group)."""
    return Group(lb, sem, [
        Field(al["name"], V.company(rng) if rng.random() < 0.5 else V.person(rng).upper(), ("account_name", "name")),
        Field(al["acc"], V.bank_account(rng), ("account_number",)),
        Field(al["bank"], f"{rng.choice(BANKS)} - {rng.choice(BANK_BRANCH)}", ("bank_name", "bank")),
    ])


# =========================================================== 13. Báo giá / Đơn đặt hàng
def make_bao_gia_don_hang(rng: random.Random) -> Doc:
    fmt, dfmt = V.MoneyFmt(rng), V.DateFmt(rng)
    rows, total = line_items(rng, PRODUCTS, fmt, n=(2, 7), price=(50_000, 9_000_000), step=10_000)
    shown, valid = printed_total(rng, total, step=10_000)
    po = rng.random() < 0.4
    lines, hf = org_header(rng, mst_p=0.7)
    items = hf + [
        Field(L(rng, "Số đơn hàng", "Mã đơn", "Số PO") if po else L(rng, "Số báo giá", "Mã báo giá", "Số"),
              V.code(rng, "PO" if po else "BG", 5), ("order_number",) if po else ("quote_number", "document_number")),
        Field(L(rng, "Ngày", "Ngày lập", "Ngày đặt hàng" if po else "Ngày báo giá"), dfmt(V.rand_date(rng)), ("date", "issue_date")),
        Group(L(rng, "Kính gửi", "Khách hàng", "Bên mua"), ("customer", "buyer"), [
            Field(L(rng, "Đơn vị", "Tên công ty"), V.company(rng), ("company_name", "name")),
            Field(L(rng, "Người liên hệ", "Người phụ trách"), V.person(rng), ("contact_name",)),
            Field(L(rng, "SĐT", "Di động"), maybe_empty(rng, V.phone(rng), 0.2), ("phone", "contact_phone")),
        ]),
        Table(L(rng, "Chi tiết báo giá", "Danh mục hàng hóa", "Bảng giá") if not po else L(rng, "Hàng hóa đặt mua", "Chi tiết đơn hàng"),
              ("items", "products"),
              [Column("STT", ("no",)), Column(L(rng, "Tên hàng", "Sản phẩm", "Mô tả"), ("item_name", "product")),
               Column(L(rng, "SL", "Số lượng"), ("quantity",)), Column(L(rng, "Đơn giá", "Giá"), ("unit_price",)),
               Column(L(rng, "Thành tiền", "Tổng"), ("amount",))],
              [[str(i + 1), n, str(q), fmt(p, unit=False), fmt(a, unit=False)] for i, (n, q, p, a) in enumerate(rows)]),
        Field(L(rng, "Tổng cộng", "Tổng giá trị", "Cộng tiền hàng"), fmt(shown), ("total_amount", "total")),
    ]
    if rng.random() < 0.5:
        items.append(Field(L(rng, "Thời gian giao hàng", "Giao hàng"), rng.choice(["3–5 ngày làm việc", "Trong 7 ngày", "Giao ngay"]), ("delivery_time",)))
    return Doc("bao_gia_don_hang", ("ĐƠN ĐẶT HÀNG" if po else rng.choice(["BẢNG BÁO GIÁ", "BÁO GIÁ"])), lines, items,
               rng.choice([None, "Báo giá có hiệu lực trong 15 ngày.", "Giá trên chưa bao gồm VAT 10%.", "Thanh toán 50% khi đặt hàng."]),
               noise(rng, slogan_p=0.15), distractors=["approver_name", "bank_swift_code", "delivery_address", "warranty_period"],
               total_valid=valid)


# =========================================================== 14. Ủy nhiệm chi / Giấy nộp tiền
def make_uy_nhiem_chi(rng: random.Random) -> Doc:
    fmt, dfmt = V.MoneyFmt(rng), V.DateFmt(rng)
    amount = V.money_amount(rng, 500_000, 900_000_000, 1_000)
    unc = rng.random() < 0.6
    al = account_labels(rng)
    pair = rng.choice([("Đơn vị trả tiền", "Đơn vị nhận tiền"), ("Bên trả tiền", "Bên nhận tiền"), ("Người chuyển", "Người hưởng")]) if unc \
        else rng.choice([("Người nộp tiền", "Đơn vị nhận tiền"), ("Bên nộp", "Bên nhận")])
    items = [
        Field(L(rng, "Số", "Số chứng từ", "Số giao dịch"), V.code(rng, "", 6), ("document_number", "transaction_id")),
        Field(L(rng, "Ngày", "Ngày lập"), dfmt(V.rand_date(rng)), ("date", "transaction_date")),
        _account(rng, pair[0], ("payer", "sender"), al),
        _account(rng, pair[1], ("payee", "beneficiary"), al),
        Field(L(rng, "Số tiền bằng số", "Số tiền"), fmt(amount), ("amount",)),
        Field(L(rng, "Số tiền bằng chữ", "Bằng chữ"), V.amount_in_words(amount), ("amount_in_words",)),
        Field(L(rng, "Nội dung", "Nội dung thanh toán", "Diễn giải"), rng.choice(
            ["Thanh toán tiền hàng theo HĐ số " + V.code(rng, "", 4), "Chuyển tiền thuê văn phòng tháng " + str(rng.randint(1, 12)),
             "Tạm ứng hợp đồng", "Nộp tiền vào tài khoản", "Trả lương tháng " + str(rng.randint(1, 12))]), ("description", "payment_content")),
        Field(L(rng, "Phí", "Phí giao dịch"), maybe_empty(rng, fmt(rng.choice([0, 3_300, 11_000, 22_000])), 0.4), ("fee", "transaction_fee")),
    ]
    return Doc("uy_nhiem_chi", "ỦY NHIỆM CHI" if unc else rng.choice(["GIẤY NỘP TIỀN", "GIẤY NỘP TIỀN VÀO TÀI KHOẢN"]),
               [], items, None, noise(rng, slogan_p=0.0, page_p=0.2),
               distractors=["bank_swift_code", "approver_name", "exchange_rate", "branch_code"])


# =========================================================== 15. Phiếu kết quả xét nghiệm
def make_ket_qua_xet_nghiem(rng: random.Random) -> Doc:
    dfmt = V.DateFmt(rng)
    tests = rng.sample(LAB_TESTS, rng.randint(3, 9))
    rows = []
    for name, unit, (lo, hi) in tests:
        val = rng.uniform(lo * 0.6, hi * 1.4) if hi > 0 else rng.uniform(0, 5)
        val_s = f"{val:.1f}" if hi < 100 else str(int(val))
        ref = f"{lo:g} - {hi:g}"
        rows.append([name, val_s, unit, ref])
    items = [
        Field(L(rng, "Họ tên", "Họ và tên người bệnh", "Bệnh nhân"), V.person(rng), ("patient_name",)),
        Field(L(rng, "Năm sinh", "Tuổi"), str(rng.randint(1945, 2015)), ("birth_year", "age")),
        Field(L(rng, "Giới tính", "Giới"), rng.choice(["Nam", "Nữ"]), ("gender",)),
        Field(L(rng, "Mã bệnh nhân", "Mã BN", "PID"), V.code(rng, "BN", 7), ("patient_id",)),
        Field(L(rng, "Khoa", "Nơi chỉ định"), rng.choice(["Nội tổng quát", "Khám bệnh", "Nội tiết", "Tim mạch", "Tiêu hóa"]), ("department",)),
        Field(L(rng, "Bác sĩ chỉ định", "BS chỉ định"), V.person(rng), ("ordering_doctor", "doctor_name")),
        Field(L(rng, "Ngày lấy mẫu", "Thời gian lấy mẫu"), dfmt(V.rand_date(rng)), ("sample_date", "collection_date")),
        Table(L(rng, "Kết quả xét nghiệm", "Kết quả", "Chỉ số xét nghiệm"), ("results", "test_results"),
              [Column(L(rng, "Tên xét nghiệm", "Xét nghiệm"), ("test_name",)), Column(L(rng, "Kết quả", "KQ"), ("result", "value")),
               Column(L(rng, "Đơn vị", "ĐV"), ("unit",)), Column(L(rng, "Trị số tham chiếu", "Khoảng tham chiếu", "CSBT"), ("reference_range",))], rows),
        Field(L(rng, "Kết luận", "Nhận xét"), maybe_empty(rng, rng.choice(["Rối loạn lipid máu", "Đường huyết tăng", "Trong giới hạn bình thường", "Đề nghị tái khám"]), 0.4), ("conclusion",)),
    ]
    return Doc("ket_qua_xet_nghiem", rng.choice(["PHIẾU KẾT QUẢ XÉT NGHIỆM", "KẾT QUẢ XÉT NGHIỆM SINH HÓA MÁU", "PHIẾU TRẢ KẾT QUẢ"]),
               [rng.choice(["BỆNH VIỆN ĐA KHOA", "PHÒNG KHÁM ĐA KHOA", "TRUNG TÂM XÉT NGHIỆM"]) + " " + rng.choice(V.CTY_TEN), V.address(rng)],
               items, rng.choice([None, "Kết quả chỉ có giá trị trên mẫu thử.", "Vui lòng mang phiếu này khi tái khám."]),
               noise(rng, slogan_p=0.0), distractors=["insurance_number", "blood_type", "room_number", "approver_name"])


# =========================================================== 16. Hóa đơn nước / viễn thông
def make_hoa_don_nuoc_vien_thong(rng: random.Random) -> Doc:
    fmt = V.MoneyFmt(rng)
    water = rng.random() < 0.5
    period = f"{rng.randint(1, 12):02d}/{rng.randint(2024, 2026)}"
    if water:
        old = rng.randint(100, 3000)
        m3 = rng.randint(4, 60)
        tiers = [(4, 6_700), (2, 12_900), (10 ** 6, 14_400)]
        rows, left, sub = [], m3, 0
        for i, (cap, price) in enumerate(tiers):
            if left <= 0:
                break
            q = min(cap, left)
            rows.append([f"Mức {i + 1}", str(q), fmt(price, unit=False), fmt(q * price, unit=False)])
            sub += q * price
            left -= q
        cols = [Column(L(rng, "Định mức", "Mức"), ("tier",)), Column(L(rng, "Khối lượng (m3)", "Số m3"), ("volume",)),
                Column("Đơn giá", ("unit_price",)), Column("Thành tiền", ("amount",))]
        extra = [Field(L(rng, "Chỉ số cũ", "CS cũ"), str(old), ("previous_reading",)),
                 Field(L(rng, "Chỉ số mới", "CS mới"), str(old + m3), ("current_reading",))]
    else:
        services = rng.sample([("Gói cước Internet", rng.choice([180_000, 220_000, 285_000])), ("Truyền hình", 88_000),
                               ("Di động trả sau", V.money_amount(rng, 50_000, 400_000)), ("Cước gọi quốc tế", V.money_amount(rng, 10_000, 200_000)),
                               ("Thuê bao cố định", 22_000)], rng.randint(2, 4))
        rows = [[s, fmt(a, unit=False)] for s, a in services]
        sub = sum(a for _, a in services)
        cols = [Column(L(rng, "Dịch vụ", "Khoản mục"), ("service",)), Column(L(rng, "Số tiền", "Thành tiền"), ("amount",))]
        extra = [Field(L(rng, "Số thuê bao", "Số hợp đồng", "Mã thuê bao"), V.code(rng, "", 9), ("subscriber_number", "contract_number"))]
    tax = sub * (5 if water else 10) // 100
    shown, valid = printed_total(rng, sub + tax, step=1)
    lines, hf = org_header(rng, rng.choice(["CÔNG TY CẤP NƯỚC", "TỔNG CÔNG TY CẤP NƯỚC SÀI GÒN", "CÔNG TY CỔ PHẦN CẤP NƯỚC"]) if water
                           else rng.choice(["TỔNG CÔNG TY VIỄN THÔNG", "TRUNG TÂM KINH DOANH VNPT", "CHI NHÁNH VIETTEL"]), mst_p=0.5)
    items = hf + [
        Field(L(rng, "Mã khách hàng", "Mã KH", "Mã danh bộ" if water else "Mã KH"), V.code(rng, "KH" if not water else "DB", 8), ("customer_id", "customer_code")),
        Field(L(rng, "Tên khách hàng", "Khách hàng", "Chủ hộ" if water else "Chủ thuê bao"), V.person(rng), ("customer_name",)),
        Field(L(rng, "Địa chỉ sử dụng", "Địa chỉ"), V.address(rng), ("address", "service_address")),
        Field(L(rng, "Kỳ hóa đơn", "Kỳ cước", "Tháng"), period, ("billing_period",)),
        *extra,
        Table(L(rng, "Chi tiết tiêu thụ", "Chi tiết tính tiền") if water else L(rng, "Chi tiết cước", "Các khoản cước"), ("billing_details", "items"), cols, rows),
        Field(L(rng, "Thuế GTGT", "VAT", "Thuế (5%)" if water else "Thuế (10%)"), fmt(tax), ("vat_amount", "tax")),
        Field(L(rng, "Tổng tiền thanh toán", "Tổng cộng", "Số tiền phải trả"), fmt(shown), ("total_amount",)),
    ]
    return Doc("hoa_don_nuoc_vien_thong", rng.choice(["HÓA ĐƠN TIỀN NƯỚC", "THÔNG BÁO TIỀN NƯỚC"]) if water else rng.choice(["HÓA ĐƠN CƯỚC VIỄN THÔNG", "THÔNG BÁO CƯỚC"]),
               lines, items, rng.choice([None, "Quý khách vui lòng thanh toán trước ngày 20.", "Thanh toán qua ứng dụng ngân hàng để được miễn phí."]),
               noise(rng, slogan_p=0.1), distractors=["meter_serial", "due_date", "contract_number" if water else "meter_serial", "approver_name"],
               total_valid=valid)


# =========================================================== 17. Biên bản bàn giao
def make_bien_ban_ban_giao(rng: random.Random) -> Doc:
    dfmt = V.DateFmt(rng)
    lb = party_labels(rng)
    pair = rng.choice([("Bên giao", "Bên nhận"), ("BÊN GIAO (Bên A)", "BÊN NHẬN (Bên B)"), ("Đại diện bên giao", "Đại diện bên nhận")])
    names = rng.sample(ASSETS, rng.randint(2, 6))
    rows = [[str(i + 1), n, str(rng.randint(1, 5)), rng.choice(["Mới", "Tốt", "Đã qua sử dụng", "Hoạt động bình thường", "Trầy nhẹ"])] for i, n in enumerate(names)]
    lines, hf = org_header(rng, mst_p=0.3)
    items = hf + [
        Field(L(rng, "Số", "Số biên bản"), V.code(rng, "BBBG-", 4), ("document_number", "record_number")),
        Field(L(rng, "Thời gian", "Ngày bàn giao", "Hôm nay"), dfmt(V.rand_date(rng)), ("handover_date", "date")),
        Field(L(rng, "Địa điểm", "Tại"), V.address(rng, 3), ("location",)),
        party(rng, pair[0], ("handing_party", "party_a"), lb),
        party(rng, pair[1], ("receiving_party", "party_b"), lb),
        Table(L(rng, "Danh mục tài sản bàn giao", "Nội dung bàn giao", "Tài sản bàn giao"), ("assets", "handover_items"),
              [Column("STT", ("no",)), Column(L(rng, "Tên tài sản", "Tên thiết bị"), ("asset_name", "item_name")),
               Column(L(rng, "Số lượng", "SL"), ("quantity",)), Column(L(rng, "Tình trạng", "Hiện trạng"), ("condition", "status"))], rows),
    ]
    return Doc("bien_ban_ban_giao", rng.choice(["BIÊN BẢN BÀN GIAO", "BIÊN BẢN BÀN GIAO TÀI SẢN", "BIÊN BẢN GIAO NHẬN THIẾT BỊ"]),
               lines, items, rng.choice([None, "Biên bản được lập thành 02 bản, mỗi bên giữ 01 bản.", "Hai bên đã kiểm tra và thống nhất nội dung trên."]),
               noise(rng, slogan_p=0.0), distractors=["witness_name", "approver_name", "contract_number", "asset_value"], layout_hint="contract")


# =========================================================== 18. Vé xe / tàu / máy bay
def make_ve_xe_may_bay(rng: random.Random) -> Doc:
    fmt, dfmt = V.MoneyFmt(rng), V.DateFmt(rng)
    kind = rng.choice(["bay", "xe", "tau"])
    d = dfmt(V.rand_date(rng))
    if kind == "bay":
        (a, an), (b, bn) = rng.sample(AIRPORTS, 2)
        title = rng.choice(["THẺ LÊN TÀU BAY", "BOARDING PASS", "VÉ ĐIỆN TỬ"])
        items = [
            Field(L(rng, "Hành khách", "Họ tên hành khách", "Passenger"), V.person(rng).upper(), ("passenger_name",)),
            Field(L(rng, "Chuyến bay", "Số hiệu chuyến bay", "Flight"), rng.choice(["VN", "VJ", "QH", "VU"]) + str(rng.randint(100, 1999)), ("flight_number",)),
            Field(L(rng, "Từ", "Điểm đi", "From"), f"{an} ({a})", ("departure", "origin")),
            Field(L(rng, "Đến", "Điểm đến", "To"), f"{bn} ({b})", ("arrival", "destination")),
            Field(L(rng, "Ngày bay", "Ngày", "Date"), d, ("departure_date", "date")),
            Field(L(rng, "Giờ khởi hành", "Giờ bay", "Time"), V.rand_time(rng), ("departure_time",)),
            Field(L(rng, "Cửa ra tàu bay", "Cửa", "Gate"), maybe_empty(rng, rng.choice("ABCDE") + str(rng.randint(1, 30)), 0.3), ("gate",)),
            Field(L(rng, "Số ghế", "Ghế", "Seat"), f"{rng.randint(1, 45)}{rng.choice('ABCDEF')}", ("seat_number", "seat")),
            Field(L(rng, "Mã đặt chỗ", "PNR", "Booking ref"), "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(6)), ("booking_code", "pnr")),
        ]
        dis = ["baggage_allowance", "ticket_price", "frequent_flyer_number"]
    else:
        c1, c2 = rng.sample(CITIES, 2)
        title = "VÉ XE KHÁCH" if kind == "xe" else rng.choice(["VÉ TÀU HỎA", "THẺ LÊN TÀU HỎA"])
        items = [
            Field(L(rng, "Mã vé", "Số vé", "Mã đặt vé"), V.code(rng, "", 8), ("ticket_number", "booking_code")),
            Field(L(rng, "Họ tên", "Hành khách", "Khách hàng"), V.person(rng), ("passenger_name",)),
            Field(L(rng, "SĐT", "Số điện thoại"), maybe_empty(rng, V.phone(rng), 0.2), ("phone",)),
            Field(L(rng, "Tuyến", "Hành trình") if kind == "xe" else L(rng, "Ga đi - Ga đến", "Hành trình"), f"{c1} - {c2}", ("route",)),
            Field(L(rng, "Ngày đi", "Ngày khởi hành"), d, ("departure_date",)),
            Field(L(rng, "Giờ xuất bến", "Giờ đi") if kind == "xe" else L(rng, "Giờ tàu chạy", "Giờ đi"), V.rand_time(rng), ("departure_time",)),
            Field(L(rng, "Số xe", "Biển số") if kind == "xe" else L(rng, "Tàu", "Mác tàu"),
                  f"{rng.randint(11, 99)}B-{rng.randint(100, 999)}.{rng.randint(10, 99)}" if kind == "xe" else f"SE{rng.randint(1, 22)}", ("vehicle_number",) if kind == "xe" else ("train_number",)),
            Field(L(rng, "Số ghế", "Ghế", "Giường") if kind == "xe" else L(rng, "Toa - Chỗ", "Chỗ ngồi"),
                  f"{rng.choice('AB')}{rng.randint(1, 40):02d}" if kind == "xe" else f"Toa {rng.randint(1, 12)} - Chỗ {rng.randint(1, 64)}", ("seat_number", "seat")),
            Field(L(rng, "Giá vé", "Thành tiền", "Giá"), fmt(V.money_amount(rng, 150_000, 1_500_000, 10_000)), ("ticket_price", "fare")),
        ]
        dis = ["baggage_allowance", "insurance_number", "approver_name"]
    lines = [rng.choice(["VIETNAM AIRLINES", "VIETJET AIR", "BAMBOO AIRWAYS"])] if kind == "bay" else (
        [rng.choice(["NHÀ XE PHƯƠNG TRANG", "XE KHÁCH THÀNH BƯỞI", "NHÀ XE HOÀNG LONG"])] if kind == "xe" else ["ĐƯỜNG SẮT VIỆT NAM"])
    return Doc("ve_xe_may_bay", title, lines, items,
               rng.choice([None, "Vui lòng có mặt trước giờ khởi hành 30 phút.", "Vé đã mua không được hoàn trả."]),
               noise(rng, slogan_p=0.2, page_p=0.0), distractors=dis, layout_hint="receipt" if rng.random() < 0.5 else "form")


# =========================================================== 19. Hóa đơn khách sạn
def make_hoa_don_khach_san(rng: random.Random) -> Doc:
    fmt, dfmt = V.MoneyFmt(rng), V.DateFmt(rng)
    nights = rng.randint(1, 5)
    ci = V.rand_date(rng)
    import datetime as dt
    co = ci + dt.timedelta(days=nights)
    picks = rng.sample(HOTEL_SERVICES[2:], rng.randint(1, 4))
    room = rng.choice(HOTEL_SERVICES[:2])
    rows = [[room[0], str(nights), fmt(room[1], unit=False), fmt(room[1] * nights, unit=False)]]
    total = room[1] * nights
    for name, price in picks:
        q = rng.randint(1, 3)
        rows.append([name, str(q), fmt(price, unit=False), fmt(price * q, unit=False)])
        total += price * q
    shown, valid = printed_total(rng, total)
    lines, hf = org_header(rng, rng.choice(["KHÁCH SẠN", "RESORT", "HOTEL"]) + " " + rng.choice(["SAO MAI", "BIỂN XANH", "HOÀNG GIA", "LOTUS", "SUNRISE"]), mst_p=0.5)
    items = hf + [
        Field(L(rng, "Số hóa đơn", "Folio No", "Số phiếu"), V.code(rng, "F", 6), ("invoice_number", "folio_number")),
        Field(L(rng, "Tên khách", "Khách hàng", "Guest"), V.person(rng), ("guest_name",)),
        Field(L(rng, "Số phòng", "Phòng", "Room"), str(rng.randint(101, 1520)), ("room_number",)),
        Field(L(rng, "Ngày đến", "Nhận phòng", "Check-in"), dfmt(ci), ("check_in_date",)),
        Field(L(rng, "Ngày đi", "Trả phòng", "Check-out"), dfmt(co), ("check_out_date",)),
        Table(L(rng, "Chi tiết dịch vụ", "Chi tiết thanh toán", "Các khoản phí"), ("charges", "items"),
              [Column(L(rng, "Dịch vụ", "Nội dung"), ("description", "service")), Column(L(rng, "SL", "Số lượng"), ("quantity",)),
               Column("Đơn giá", ("unit_price",)), Column("Thành tiền", ("amount",))], rows),
        Field(L(rng, "Tổng cộng", "Tổng thanh toán", "Total"), fmt(shown), ("total_amount",)),
        Field(L(rng, "Hình thức thanh toán", "Thanh toán"), rng.choice(["Tiền mặt", "Thẻ tín dụng", "Chuyển khoản"]), ("payment_method",)),
    ]
    return Doc("hoa_don_khach_san", rng.choice(["HÓA ĐƠN THANH TOÁN", "PHIẾU THANH TOÁN PHÒNG", "GUEST FOLIO"]), lines, items,
               rng.choice([None, "Giá đã bao gồm phí phục vụ và VAT."]), noise(rng, slogan_p=0.4),
               distractors=["deposit_amount", "booking_code", "approver_name", "nationality"], total_valid=valid)


# =========================================================== 20. Biên lai học phí
def make_bien_lai_hoc_phi(rng: random.Random) -> Doc:
    fmt, dfmt = V.MoneyFmt(rng), V.DateFmt(rng)
    picks = [TUITION_ITEMS[0]] + rng.sample(TUITION_ITEMS[1:], rng.randint(0, 3))
    rows, total = [], 0
    for i, (name, (lo, hi)) in enumerate(picks):
        a = V.money_amount(rng, lo, hi, 10_000) if lo != hi else lo
        rows.append([str(i + 1), name, fmt(a, unit=False)])
        total += a
    shown, valid = printed_total(rng, total, step=10_000)
    items = [
        Field(L(rng, "Số biên lai", "Số", "Ký hiệu"), V.code(rng, "BL", 6), ("receipt_number",)),
        Field(L(rng, "Họ và tên sinh viên", "Họ tên", "Sinh viên"), V.person(rng), ("student_name",)),
        Field(L(rng, "Mã số sinh viên", "MSSV", "Mã SV"), str(rng.randint(2010000, 2499999)), ("student_id",)),
        Field(L(rng, "Lớp", "Lớp học"), f"{rng.choice(['CQ', 'KH', 'MT', 'DT'])}{rng.randint(20, 25)}{rng.choice('ABCD')}{rng.randint(1, 9)}", ("class_name", "class")),
        Field(L(rng, "Khoa", "Ngành"), rng.choice(["Khoa học máy tính", "Kỹ thuật điện", "Quản trị kinh doanh", "Cơ khí", "Kế toán"]), ("faculty", "major")),
        Field(L(rng, "Học kỳ", "Kỳ học"), f"HK{rng.randint(1, 3)} {rng.randint(2023, 2026)}-{rng.randint(2024, 2027)}", ("semester",)),
        Table(L(rng, "Các khoản thu", "Nội dung thu", "Chi tiết"), ("fee_items", "items"),
              [Column("STT", ("no",)), Column(L(rng, "Khoản thu", "Nội dung"), ("description",)), Column(L(rng, "Số tiền", "Thành tiền"), ("amount",))], rows),
        Field(L(rng, "Tổng cộng", "Tổng số tiền"), fmt(shown), ("total_amount",)),
        Field(L(rng, "Hình thức nộp", "Hình thức thanh toán"), rng.choice(["Chuyển khoản", "Tiền mặt", "BIDV Smart Banking"]), ("payment_method",)),
        Field(L(rng, "Ngày thu", "Ngày nộp"), dfmt(V.rand_date(rng)), ("payment_date", "date")),
    ]
    return Doc("bien_lai_hoc_phi", rng.choice(["BIÊN LAI THU HỌC PHÍ", "BIÊN LAI THU TIỀN", "PHIẾU THU HỌC PHÍ"]),
               [rng.choice(["TRƯỜNG ĐẠI HỌC BÁCH KHOA", "TRƯỜNG ĐẠI HỌC KINH TẾ", "TRƯỜNG CAO ĐẲNG KỸ THUẬT"]) + " " + rng.choice(["TP.HCM", "HÀ NỘI", "ĐÀ NẴNG"]),
                "PHÒNG KẾ HOẠCH - TÀI CHÍNH"],
               items, rng.choice([None, "Biên lai không có giá trị khi bị tẩy xóa.", "Sinh viên giữ biên lai để đối chiếu."]),
               noise(rng, slogan_p=0.0), distractors=["scholarship_amount", "bank_swift_code", "approver_name", "date_of_birth"], total_valid=valid)


# =========================================================== 21. Phiếu bảo hành / tiếp nhận sửa chữa
def make_phieu_bao_hanh_sua_chua(rng: random.Random) -> Doc:
    fmt, dfmt = V.MoneyFmt(rng), V.DateFmt(rng)
    repair = rng.random() < 0.6
    lines, hf = org_header(rng, rng.choice(["TRUNG TÂM BẢO HÀNH", "CỬA HÀNG ĐIỆN MÁY", "TRUNG TÂM SỬA CHỮA"]) + " " + rng.choice(["NAM PHÁT", "AN KHANG", "THÀNH CÔNG", "MINH QUÂN"]), mst_p=0.2)
    items = hf + [
        Field(L(rng, "Số phiếu", "Mã phiếu", "Số"), V.code(rng, "TN" if repair else "BH", 6), ("ticket_number", "document_number")),
        Field(L(rng, "Ngày nhận", "Ngày tiếp nhận") if repair else L(rng, "Ngày mua", "Ngày kích hoạt"), dfmt(V.rand_date(rng)), ("received_date",) if repair else ("purchase_date",)),
        Field(L(rng, "Khách hàng", "Tên khách hàng", "Họ tên"), V.person(rng), ("customer_name",)),
        Field(L(rng, "SĐT khách hàng", "Số điện thoại", "Di động"), V.phone(rng), ("customer_phone", "phone")),
        Field(L(rng, "Tên sản phẩm", "Thiết bị", "Model"), rng.choice(DEVICES), ("product_name", "device")),
        Field(L(rng, "Số serial", "IMEI/Serial", "S/N"), V.code(rng, rng.choice(["SN", "IMEI", ""]), 10), ("serial_number",)),
    ]
    if repair:
        items += [
            Field(L(rng, "Tình trạng", "Mô tả lỗi", "Hiện trạng"), rng.choice(FAULTS), ("issue_description", "fault")),
            Field(L(rng, "Phụ kiện kèm theo", "Phụ kiện"), maybe_empty(rng, rng.choice(["Sạc, cáp", "Hộp, sạc", "Không"]), 0.4), ("accessories",)),
            Field(L(rng, "Ngày hẹn trả", "Hẹn trả"), maybe_empty(rng, dfmt(V.rand_date(rng)), 0.3), ("expected_return_date",)),
            Field(L(rng, "Chi phí dự kiến", "Báo giá sửa chữa"), maybe_empty(rng, fmt(V.money_amount(rng, 100_000, 4_000_000, 50_000)), 0.4), ("estimated_cost",)),
        ]
    else:
        items += [
            Field(L(rng, "Thời hạn bảo hành", "Bảo hành"), rng.choice(["12 tháng", "24 tháng", "6 tháng", "36 tháng"]), ("warranty_period",)),
            Field(L(rng, "Số hóa đơn", "Hóa đơn số"), maybe_empty(rng, V.code(rng, "HD", 6), 0.3), ("invoice_number",)),
        ]
    return Doc("phieu_bao_hanh_sua_chua", ("PHIẾU TIẾP NHẬN SỬA CHỮA" if repair else rng.choice(["PHIẾU BẢO HÀNH", "THẺ BẢO HÀNH"])),
               lines, items, rng.choice([None, "Không bảo hành sản phẩm bị rơi vỡ, vào nước.", "Quá 30 ngày không nhận máy, cửa hàng không chịu trách nhiệm."]),
               noise(rng, slogan_p=0.2), distractors=["technician_name", "approver_name", "warranty_period" if repair else "estimated_cost"])


# =========================================================== 22. Biên lai chuyển khoản (ảnh chụp màn hình app)
def make_bien_lai_chuyen_khoan(rng: random.Random) -> Doc:
    fmt = V.MoneyFmt(rng)
    d = V.rand_date(rng)
    amount = V.money_amount(rng, 10_000, 50_000_000, 1_000)
    items = [
        Field(L(rng, "Số tiền", "Số tiền chuyển"), fmt(amount), ("amount",)),
        Field(L(rng, "Thời gian", "Ngày giao dịch", "Thời gian giao dịch"), f"{V.rand_time(rng)} {d.strftime('%d/%m/%Y')}", ("transaction_time", "date")),
        Field(L(rng, "Mã giao dịch", "Số tham chiếu", "Mã tham chiếu"), V.code(rng, rng.choice(["FT", "", "TT"]), 12), ("transaction_id", "reference_number")),
        Field(L(rng, "Tài khoản nguồn", "Từ tài khoản"), V.bank_account(rng), ("source_account",)),
        Field(L(rng, "Tên người nhận", "Người hưởng", "Người thụ hưởng"), V.person(rng).upper(), ("beneficiary_name", "receiver_name")),
        Field(L(rng, "Tài khoản nhận", "Số tài khoản thụ hưởng"), V.bank_account(rng), ("beneficiary_account",)),
        Field(L(rng, "Ngân hàng nhận", "Ngân hàng thụ hưởng"), rng.choice(BANKS), ("beneficiary_bank", "bank")),
        Field(L(rng, "Nội dung", "Nội dung chuyển khoản", "Lời nhắn"), rng.choice(["chuyen tien", "Thanh toan don hang " + V.code(rng, "", 5), "tra tien an trua", "hoc phi thang " + str(rng.randint(1, 12))]), ("description", "message")),
        Field(L(rng, "Phí giao dịch", "Phí"), rng.choice(["Miễn phí", fmt(0), fmt(1_100)]), ("fee", "transaction_fee")),
    ]
    return Doc("bien_lai_chuyen_khoan", rng.choice(["CHUYỂN KHOẢN THÀNH CÔNG", "Giao dịch thành công", "BIÊN LAI CHUYỂN TIỀN"]),
               [rng.choice(BANKS)] if rng.random() < 0.5 else [], items, None, noise(rng, slogan_p=0.3, page_p=0.0, wm_p=0.0),
               distractors=["bank_swift_code", "branch_code", "exchange_rate", "approver_name"], layout_hint="receipt")


NEW_DOMAINS = {
    "bao_gia_don_hang": make_bao_gia_don_hang,
    "uy_nhiem_chi": make_uy_nhiem_chi,
    "ket_qua_xet_nghiem": make_ket_qua_xet_nghiem,
    "hoa_don_nuoc_vien_thong": make_hoa_don_nuoc_vien_thong,
    "bien_ban_ban_giao": make_bien_ban_ban_giao,
    "ve_xe_may_bay": make_ve_xe_may_bay,
    "hoa_don_khach_san": make_hoa_don_khach_san,
    "bien_lai_hoc_phi": make_bien_lai_hoc_phi,
    "phieu_bao_hanh_sua_chua": make_phieu_bao_hanh_sua_chua,
    "bien_lai_chuyen_khoan": make_bien_lai_chuyen_khoan,
}
