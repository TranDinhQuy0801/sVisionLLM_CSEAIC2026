"""synth_v4 (D-018): tài liệu theo phong cách bộ sinh đề của BTC (5 mẫu TRAIN_TUTORIAL vòng chung kết).

Đặc điểm rút ra từ 5 ground truth mẫu (xem docs/finals/btc_samples.md):
- Định dạng tiền/ngày LẪN LỘN THEO TỪNG Ô trong cùng tài liệu ("26.000đ", "78.000 VNĐ", "138,000 đ";
  "22/03/2025", "01-02-2025") → model phải chép nguyên văn từng ô, không chuẩn hóa theo kiểu đa số.
- Nhãn ghép bằng "/" ("Chủ tài khoản / KH" → chu_tai_khoan_kh) và viết tắt dày (Số HĐ, HTTT, DVT, SL, DG, TC, Điểm QT).
- Mã chứng từ dạng "TR-01-4115"; ngày trường đơn thường "dd-mm-yyyy"; SĐT/MST/CCCD là chuỗi số liền.
- Tên người đảo thứ tự kiểu Faker ("Hải Thị Bùi", "Duyên Hoàng"), có thể kèm danh xưng ("Chị Phương Lê").
- Địa chỉ trong thân kiểu Faker, không dấu phẩy ("Số 75/217 Khóm 52 phố Đồng Khởi phường An Bình Thành phố Huế");
  địa chỉ ở header ngắn có viết tắt ("312 Cách Mạng Tháng 8, Q.3, TP.HCM").
- Trường được trộn chéo chủ đề (biên bản bảo trì có "Người gửi / Bộ phận", "Ghi chú: Hàng dễ vỡ"); tổng in có thể SAI;
  bảng có thể lặp dòng; ô trống → null; có tài liệu không có header.
Năm họ chủ đề trùng 5 gói chung kết: thương mại, hành chính–nhân sự, y tế–giáo dục, tài chính–tiện ích, logistics–kỹ thuật.
"""
from __future__ import annotations

import random

from . import vi_gen as V
from .compile import normalize_key
from .doc_ast import Column, Doc, Field, Group, Noise, Table

# ------------------------------------------------------------------ giá trị kiểu BTC
MONEY_STYLES = [(("dot", "đ"), 30), (("dot", " VNĐ"), 28), (("comma", " đ"), 24), (("dot", " đ"), 6),
                (("comma", "đ"), 4), (("comma", " VNĐ"), 4), (("dot", ""), 2), (("comma", ""), 2)]
DATE_STYLES = [("%d-%m-%Y", 50), ("%d/%m/%Y", 42), ("%d.%m.%Y", 4), ("%d/%m/%y", 4)]


def wpick(rng, pairs):
    x, acc = rng.random() * sum(w for _, w in pairs), 0.0
    for v, w in pairs:
        acc += w
        if x < acc:
            return v
    return pairs[-1][0]


class MixMoney:
    """70%: mỗi ô một kiểu (như BTC). 30%: cả tài liệu một kiểu."""

    def __init__(self, rng):
        self.rng = rng
        self.fixed = None if rng.random() < 0.7 else wpick(rng, MONEY_STYLES)

    def __call__(self, amount: int) -> str:
        sep, unit = self.fixed or wpick(self.rng, MONEY_STYLES)
        s = f"{amount:,}"
        return (s.replace(",", ".") if sep == "dot" else s) + unit


class MixDate:
    def __init__(self, rng):
        self.rng = rng
        self.fixed = None if rng.random() < 0.6 else wpick(rng, DATE_STYLES)

    def __call__(self, d=None) -> str:
        d = d or V.rand_date(self.rng, 2024, 2026)
        return d.strftime(self.fixed or wpick(self.rng, DATE_STYLES))


PFX = ["TR", "HD", "PX", "GD", "BB", "DH", "PT", "VC", "KT", "NS", "YT", "GV", "BT", "LG", "TC", "PN", "UN", "SV", "BN", "XN"]


def doc_code(rng) -> str:
    pfx = rng.choice(PFX) if rng.random() < 0.85 else "".join(rng.choice("ABCDEGHKLMNPQRSTUVX") for _ in range(2))
    r = rng.random()
    if r < 0.7:
        return f"{pfx}-{rng.randint(1, 40):02d}-{rng.randint(1000, 9999)}"
    if r < 0.85:
        return f"{pfx}{rng.randint(10000, 999999)}"
    return f"{rng.randint(1, 999):03d}/{rng.randint(2024, 2026)}/{pfx}"


def digits(rng, n, lead=None) -> str:
    return (lead or str(rng.randint(0, 9))) + "".join(str(rng.randint(0, 9)) for _ in range(n - 1))


def phone10(rng):
    return rng.choice(["090", "091", "093", "097", "098", "032", "035", "038", "070", "076", "081", "083", "086", "088", "096"]) + digits(rng, 7)


def tax10(rng):
    return digits(rng, 10) if rng.random() < 0.9 else digits(rng, 10) + f"-{rng.randint(1, 999):03d}"


def cccd(rng):
    return "0" + digits(rng, 11)


HONOR = ["Anh", "Chị", "Ông", "Bà", "Cô", "Chú", "Em"]
TEN_X = ["Nhật", "Duyên", "Phú", "Hải", "Mai", "Phương", "Khôi", "Tú", "Thư", "Hân", "Bảo", "Kiên", "Đạt", "Như"]


def name(rng) -> str:
    g = rng.choice("MF")
    ho = rng.choice(V.HO)
    dem = rng.choice(V.DEM_NAM if g == "M" else V.DEM_NU)
    ten = rng.choice((V.TEN_NAM if g == "M" else V.TEN_NU) + TEN_X)
    r = rng.random()
    if r < 0.35:
        s = f"{ho} {dem} {ten}"
    elif r < 0.6:
        s = f"{ten} {ho}"
    elif r < 0.8:
        s = f"{ten} {dem} {ho}"
    else:
        s = f"{ho} {ten}"
    return f"{rng.choice(HONOR)} {s}" if rng.random() < 0.1 else s


WARDS = ["An Bình", "Đông Hải", "Tân Phú", "Hòa Khánh", "Bến Thành", "Phú Mỹ", "Thạch Thang", "Vĩnh Ninh",
         "Trung Hòa", "Long Biên", "Tân Định", "An Phú", "Hòa Minh", "Quang Trung", "Thủy Xuân", "Nghĩa Đô"]
PROVS = ["Thành phố Huế", "Sơn La", "Hà Giang", "Bình Định", "Thành phố Hồ Chí Minh", "Hà Nội", "Đà Nẵng",
         "Cần Thơ", "Nghệ An", "Lào Cai", "Quảng Ngãi", "Bắc Ninh", "Long An", "Kiên Giang", "Thái Bình", "Gia Lai"]
STREETS = V.DUONG + ["Xô Viết Nghệ Tĩnh", "Đồng Khởi", "Cách Mạng Tháng 8", "Lê Văn Sỹ", "Phan Xích Long"]


def body_address(rng) -> str:
    if rng.random() < 0.35:
        return V.address(rng)
    a, b = rng.randint(1, 300), rng.randint(1, 400)
    parts = [rng.choice([f"Số {a}/{b}", f"{a}/{b}", f"Số {a}", str(a)]),
             rng.choice([f"Khóm {rng.randint(1, 80)}", f"Ngõ {rng.randint(1, 300)}", f"Hẻm {rng.randint(1, 200)}",
                         f"Tổ {rng.randint(1, 40)}", f"Ấp {rng.randint(1, 20)}", "", ""]),
             rng.choice(["phố ", "đường ", ""]) + rng.choice(STREETS),
             rng.choice(["phường", "xã", "thị trấn", "Phường"]) + " " + rng.choice(WARDS),
             rng.choice(PROVS)]
    return " ".join(p for p in parts if p)


DISTRICTS = ["Q.1", "Q.3", "Q.5", "Q.10", "Q.Bình Thạnh", "Q.Tân Bình", "Q.Cầu Giấy", "Q.Đống Đa", "Q.Hải Châu",
             "Q. Ba Đình", "TP. Thủ Đức", "Q.Ninh Kiều", "Q.Thanh Khê", "Q. Hoàn Kiếm"]
CITIES = ["TP.HCM", "TP.HCM", "Hà Nội", "Đà Nẵng", "TP. Cần Thơ", "Hải Phòng", "TP. Hồ Chí Minh"]
ORG_KIND = {
    "tm": ["TRUNG TÂM ĐIỆN MÁY", "SIÊU THỊ", "CÔNG TY TNHH THƯƠNG MẠI", "CỬA HÀNG", "CÔNG TY CỔ PHẦN BÁN LẺ", "NHÀ PHÂN PHỐI"],
    "hc": ["CÔNG TY TNHH THƯƠNG MẠI", "CÔNG TY CỔ PHẦN", "TRUNG TÂM ĐIỆN MÁY", "VĂN PHÒNG CÔNG CHỨNG", "CÔNG TY TNHH DỊCH VỤ"],
    "yg": ["TRUNG TÂM ĐÀO TẠO", "TRƯỜNG ĐẠI HỌC", "TRƯỜNG CAO ĐẲNG", "BỆNH VIỆN ĐA KHOA", "PHÒNG KHÁM ĐA KHOA", "TRUNG TÂM Y TẾ"],
    "tc": ["NGÂN HÀNG TMCP", "CÔNG TY ĐIỆN LỰC", "CÔNG TY CẤP NƯỚC", "CÔNG TY TÀI CHÍNH", "CÔNG TY VIỄN THÔNG"],
    "lg": ["CÔNG TY TNHH THƯƠNG MẠI", "CÔNG TY VẬN TẢI", "CÔNG TY CỔ PHẦN LOGISTICS", "CÔNG TY TNHH KỸ THUẬT", "KHO VẬN"],
}
ORG_NAME = V.CTY_TEN + ["HOÀNG HÀ", "AN PHÁT", "KỸ NĂNG TOÀN CẦU", "SÀI GÒN", "ĐẠI VIỆT", "MIỀN TRUNG", "THÀNH CÔNG",
                        "PHÚ THÁI", "QUỐC TẾ", "TÂN HOÀNG MINH", "NAM VIỆT", "HÒA BÌNH"]


def org(rng, fam) -> str:
    return f"{rng.choice(ORG_KIND[fam])} {rng.choice(ORG_NAME)}"


def short_addr(rng) -> str:
    return f"{rng.randint(1, 450)} {rng.choice(STREETS)}, {rng.choice(DISTRICTS)}, {rng.choice(CITIES)}"


def header(rng, fam, p_none=0.15):
    if rng.random() < p_none:
        return [], []
    lines = [org(rng, fam)]
    if rng.random() < 0.9:
        lines.append(short_addr(rng))
    hf = []
    if rng.random() < 0.8:
        hf.append(Field(rng.choice(["MST", "MST", "Mã số thuế"]), tax10(rng), ("tax_code", "seller_tax_code", "tax_id"), zone="header"))
    if rng.random() < 0.15:
        hf.append(Field(rng.choice(["Hotline", "ĐT"]), phone10(rng), ("hotline", "contact_phone"), zone="header"))
    return lines, hf


FOOTERS = ["Chứng từ có giá trị lưu hành nội bộ và đối soát kế toán.",
           "Mọi thắc mắc xin liên hệ bộ phận CSKH trong vòng 07 ngày.",
           "Vui lòng kiểm tra kỹ thông tin trước khi ký nhận.",
           "Hóa đơn điện tử sẽ được gửi qua email trong vòng 24 giờ.",
           "Văn bản được lập thành 02 bản, mỗi bên giữ 01 bản có giá trị như nhau.",
           "Kết quả chỉ có giá trị trên mẫu thử được gửi đến.",
           "Phiếu này là căn cứ để giải quyết khiếu nại (nếu có).",
           "Hàng đã mua miễn đổi trả sau 03 ngày."]
SLOGANS = ["Cảm ơn quý khách!", "Cảm ơn quý khách đã sử dụng dịch vụ!", "Trân trọng cảm ơn!", "Hẹn gặp lại quý khách!",
           "Cảm ơn quý khách đã mua sắm!"]
WMS = ["LƯU NỘI BỘ", "BẢN SAO", "LƯU NỘI BỘ", "BẢN SAO", "MẬT", "COPY", "BẢN NHÁP"]


def btc_noise(rng):
    return Noise(slogan=rng.choice(SLOGANS) if rng.random() < 0.45 else None,
                 page_no=rng.choice(["Trang 1/2", "Trang 1/1", "Trang 2/2", "Trang 1/3"]) if rng.random() < 0.5 else None,
                 watermark=rng.choice(WMS) if rng.random() < 0.55 else None)


# ------------------------------------------------------------------ dựng trường
class Ctx:
    def __init__(self, rng):
        self.rng, self.m, self.d = rng, MixMoney(rng), MixDate(rng)
        # trường đơn: BTC hay dùng dd-mm-yyyy; ô bảng thì lẫn lộn
        self.fd = MixDate(rng) if rng.random() < 0.4 else (lambda d=None, s=wpick(rng, DATE_STYLES[:2]): (d or V.rand_date(rng, 2024, 2026)).strftime(s))


def build_fields(rng, specs, used: set, p_null=0.08):
    """specs: [(nhãn | tuple nhãn, sem, hàm sinh giá trị (rng)→str, xác suất xuất hiện)] → list Field theo thứ tự."""
    out = []
    for labels, sem, gen, p in specs:
        if rng.random() >= p:
            continue
        lb = rng.choice(labels) if isinstance(labels, tuple) else labels
        k = normalize_key(lb)
        if k in used or k in ("document_title", "header_info", "footer_note"):
            continue
        used.add(k)
        v = gen(rng)
        out.append(Field(lb, None if (v is None or rng.random() < p_null) else v, sem))
    return out


def mk_table(rng, titles, sem, cols, rows, p_null_cell=0.02):
    """cols: [(nhãn | tuple, sem, key nội bộ, bắt buộc?)]; rows: list dict key nội bộ → str. Bỏ ngẫu nhiên cột không bắt buộc."""
    keep = [c for c in cols if c[3] or rng.random() < 0.75]
    labels, seen = [], set()
    columns, keys = [], []
    for lb, csem, key, _ in keep:
        lb = rng.choice(lb) if isinstance(lb, tuple) else lb
        if normalize_key(lb) in seen:
            continue
        seen.add(normalize_key(lb))
        columns.append(Column(lb, csem))
        keys.append(key)
    trows = [[(None if (rng.random() < p_null_cell and k not in ("stt", "name")) else r.get(k)) for k in keys] for r in rows]
    return Table(rng.choice(titles), sem, columns, trows)


def printed(rng, total, step=1000):
    from .domains import printed_total
    return printed_total(rng, total, step=step)


def tail(rng, ctx, fam, items, title, lines, valid=None, distract=(), hint="form", p_footer=0.6):
    return Doc(f"btc_{fam}", title, lines, items, rng.choice(FOOTERS) if rng.random() < p_footer else None,
               btc_noise(rng), distractors=list(distract), total_valid=valid, layout_hint=hint)


CROSS = [  # trường trộn chéo chủ đề như mẫu BTC
    (("Ghi chú",), ("note", "remarks"), lambda r: r.choice(["Hàng dễ vỡ - Xin nhẹ tay", "Giao trong giờ hành chính", "Đã kiểm tra đủ số lượng",
                                                           "Thanh toán trước ngày 25", "Liên hệ trước khi giao", "Ưu tiên xử lý"]), 0.12),
    (("SĐT liên hệ", "SĐT"), ("contact_phone", "phone"), phone10, 0.12),
    (("Người lập", "Người lập phiếu"), ("prepared_by", "creator"), name, 0.12),
    (("Email",), ("email",), lambda r: V.email(r), 0.08),
    (("Mã KH", "Mã khách hàng"), ("customer_id", "customer_code"), lambda r: doc_code(r), 0.08),
]


def cross(rng, used):
    return build_fields(rng, CROSS, used)


# ================================================================== 1. Thương mại / bán lẻ / hóa đơn
PRODUCTS = [("Sữa chua Vinamilk (4h)", "Lốc", 26000), ("Bột giặt OMO 3kg", "Túi", 138000), ("Giấy in A4 Double A", "Ram", 85000),
            ("Cà phê sữa đá", "Ly", 35000), ("Nước mắm Nam Ngư 500ml", "Chai", 32000), ("Dầu ăn Tường An 1L", "Chai", 52000),
            ("Mì Hảo Hảo (thùng 30 gói)", "Thùng", 115000), ("Bia Tiger lon 330ml", "Lon", 18000), ("Nồi cơm điện Sharp 1.8L", "Cái", 890000),
            ("Quạt đứng Senko", "Cái", 450000), ("Bàn ủi Philips", "Cái", 520000), ("Tai nghe Bluetooth", "Cái", 390000),
            ("Chuột không dây Logitech", "Cái", 250000), ("Bình nước Lock&Lock 1L", "Cái", 120000), ("Kem đánh răng P/S 230g", "Tuýp", 36000),
            ("Nước giặt Ariel 2kg", "Túi", 165000), ("Gạo ST25 túi 5kg", "Túi", 185000), ("Pin AA Panasonic (vỉ 4)", "Vỉ", 42000),
            ("Ổ cắm điện Lioa", "Cái", 145000), ("Bóng đèn LED Rạng Đông 9W", "Bóng", 45000), ("Trà xanh Không Độ 455ml", "Chai", 10000),
            ("Bánh Chocopie hộp 12", "Hộp", 58000), ("Sữa tươi TH True Milk 1L", "Hộp", 38000), ("Máy sấy tóc Panasonic", "Cái", 410000),
            ("Ấm siêu tốc Sunhouse", "Cái", 260000), ("Khăn giấy Pulppy", "Gói", 22000), ("Dầu gội Clear 650g", "Chai", 175000)]
PAY = ["Tiền mặt", "Chuyển khoản", "Thẻ ATM/Visa", "Ví MoMo", "TM/CK", "Quẹt thẻ", "VNPay QR"]


def make_thuong_mai(rng):
    ctx = Ctx(rng)
    lines, hf = header(rng, "tm")
    used = {normalize_key(f.label) for f in hf}
    title = rng.choice(["HÓA ĐƠN BÁN LẺ SIÊU THỊ", "HÓA ĐƠN BÁN HÀNG", "PHIẾU THANH TOÁN", "HÓA ĐƠN GIÁ TRỊ GIA TĂNG",
                        "ĐƠN ĐẶT HÀNG", "PHIẾU BÁN HÀNG", "BIÊN LAI THU TIỀN", "PHIẾU GIAO HÀNG KIÊM HÓA ĐƠN"])
    top = build_fields(rng, [
        (("Số HĐ", "Số hóa đơn", "Mã HĐ", "Số phiếu"), ("invoice_number", "invoice_no", "receipt_number"), doc_code, 0.95),
        (("Ngày lập", "Ngày bán", "Ngày HĐ"), ("issue_date", "invoice_date", "date"), lambda r: ctx.fd(), 0.95),
        (("Hạn thanh toán", "Hạn TT"), ("due_date", "payment_due_date"), lambda r: ctx.fd(), 0.45),
        (("Khách hàng", "Tên KH", "Người mua"), ("customer_name", "buyer_name"), name, 0.9),
        (("MST bên mua", "MST KH", "MST người mua"), ("buyer_tax_code", "customer_tax_code"), lambda r: tax10(r) if r.random() < 0.5 else None, 0.5),
        (("SĐT KH", "SĐT", "Điện thoại"), ("customer_phone", "phone"), phone10, 0.7),
        (("Địa chỉ", "Địa chỉ KH"), ("customer_address", "address"), body_address, 0.3),
        (("HTTT", "Hình thức TT", "Hình thức thanh toán"), ("payment_method",), lambda r: r.choice(PAY), 0.8),
        (("Thu ngân", "NV bán hàng"), ("cashier", "staff_name"), name, 0.25),
    ], used) + cross(rng, used)
    n = rng.randint(2, 8)
    rows, total = [], 0
    for i in range(n):
        nm, unit, base = rng.choice(PRODUCTS)  # có thể lặp mặt hàng như BTC
        price = max(1000, round(base * rng.uniform(0.8, 1.2) / 1000) * 1000)
        q = rng.choice([1, 1, 2, 2, 3, 3, 4, 5, 6, 10])
        total += q * price
        rows.append({"stt": str(i + 1), "name": nm, "dvt": unit, "sl": str(q), "dg": ctx.m(price), "tt": ctx.m(q * price)})
    table = mk_table(rng, ("Chi tiết hàng hóa", "Danh sách hàng hóa", "Chi tiết đơn hàng", "Danh mục sản phẩm"), ("items", "line_items", "products"), [
        (("STT", "STT", "TT"), ("no", "index"), "stt", False), (("Tên hàng", "Tên hàng hóa", "Sản phẩm", "Mặt hàng"), ("item_name", "product_name"), "name", True),
        (("DVT", "ĐVT", "Đơn vị"), ("unit",), "dvt", False), (("SL", "Số lượng"), ("quantity", "qty"), "sl", True),
        (("DG", "Đơn giá", "ĐG"), ("unit_price", "price"), "dg", False), (("Thành tiền", "T.Tiền"), ("amount", "line_total"), "tt", True)], rows)
    ck = 0 if rng.random() < 0.55 else rng.choice([round(total * rng.choice([0.03, 0.05, 0.1]) / 1000) * 1000, 50000, 20000])
    vat = round(total * 0.08 / 1000) * 1000 if rng.random() < 0.25 else 0
    shown, valid = printed(rng, total - ck + vat)
    tot = [Field(rng.choice(["Cộng tiền hàng", "Tổng tiền hàng", "Cộng"]), ctx.m(total), ("subtotal", "total_before_discount"))]
    if rng.random() < 0.7:
        tot.append(Field(rng.choice(["CK", "Chiết khấu", "Giảm giá"]), ctx.m(ck) if ck else None, ("discount", "discount_amount")))
    if vat:
        tot.append(Field(rng.choice(["VAT (8%)", "Thuế GTGT", "VAT"]), ctx.m(vat), ("vat_amount", "tax_amount")))
    tot.append(Field(rng.choice(["Tổng thanh toán", "Tổng cộng", "TỔNG CỘNG", "Tổng tiền"]), ctx.m(shown), ("total_amount", "grand_total", "total")))
    return tail(rng, ctx, "thuong_mai", hf + top + [table] + tot, title, lines, valid,
                ["loyalty_card_number", "branch_code", "cashier_id", "delivery_date", "bank_swift_code"],
                hint="receipt" if rng.random() < 0.12 else "form")


# ================================================================== 2. Hành chính / pháp lý / nhân sự
CITY_SIGN = ["TP. Hồ Chí Minh", "Hà Nội", "Đà Nẵng", "Cần Thơ", "Hải Phòng", "Nha Trang", "Huế", "Biên Hòa"]
POSITIONS = ["Nhân viên kinh doanh", "Kỹ sư phần mềm", "Kế toán viên", "Chuyên viên nhân sự", "Trưởng phòng", "Nhân viên kho", "Giám đốc"]
DEPTS = ["Phòng Kinh doanh", "Phòng Kế toán", "Phòng Nhân sự", "Phòng Kỹ thuật", "Ban Giám đốc", "Phòng Hành chính", "Kho vận"]


def party_fields(rng, ctx):
    return build_fields(rng, [
        (("Họ và tên", "Họ tên", "Ông/Bà"), ("full_name", "name"), name, 1.0),
        (("Chức vụ",), ("position", "title"), lambda r: r.choice(POSITIONS), 0.2),
        (("Ngày sinh",), ("date_of_birth", "dob"), lambda r: ctx.fd(V.rand_date(r, 1965, 2004)), 0.25),
        (("Số CCCD", "CCCD", "CCCD/CMND"), ("id_number", "citizen_id"), lambda r: cccd(r) if r.random() < 0.85 else None, 0.85),
        (("SĐT", "Điện thoại", "Số điện thoại"), ("phone", "phone_number"), phone10, 0.85),
        (("Địa chỉ", "Địa chỉ thường trú", "Nơi cư trú"), ("address", "permanent_address"), body_address, 0.85),
        (("MST",), ("tax_code",), tax10, 0.1),
        (("Email",), ("email",), lambda r: V.email(r), 0.1),
    ], set(), p_null=0.06)


def make_hanh_chinh(rng):
    ctx = Ctx(rng)
    lines, hf = header(rng, "hc", p_none=0.2)
    if not lines and rng.random() < 0.5:
        lines = ["CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM", "Độc lập - Tự do - Hạnh phúc"]
    used = {normalize_key(f.label) for f in hf}
    if rng.random() < 0.65:  # hợp đồng / thỏa thuận 2 bên
        title, pair, val_lb = rng.choice([
            ("HỢP ĐỒNG LAO ĐỘNG", ("BÊN A", "BÊN B"), ("Giá trị hợp đồng", "Mức lương", "Lương cơ bản")),
            ("HỢP ĐỒNG THUÊ NHÀ", ("BÊN CHO THUÊ", "BÊN THUÊ"), ("Giá thuê", "Giá trị hợp đồng", "Tiền thuê/tháng")),
            ("HỢP ĐỒNG DỊCH VỤ", ("BÊN A", "BÊN B"), ("Giá trị hợp đồng", "Phí dịch vụ")),
            ("HỢP ĐỒNG MUA BÁN", ("BÊN BÁN", "BÊN MUA"), ("Giá trị hợp đồng", "Tổng giá trị")),
            ("BIÊN BẢN THỎA THUẬN", ("BÊN A", "BÊN B"), ("Giá trị thỏa thuận", "Số tiền")),
            ("HỢP ĐỒNG ỦY QUYỀN", ("BÊN ỦY QUYỀN", "BÊN ĐƯỢC ỦY QUYỀN"), ("Thù lao", "Giá trị hợp đồng")),
        ])
        if rng.random() < 0.3:
            pair = tuple(p.title().replace("Bên ", "Bên ") for p in pair)
        top = build_fields(rng, [
            (("Số văn bản", "Số HĐ", "Số hợp đồng", "Số"), ("contract_number", "document_number"), doc_code, 0.95),
            (("Ngày lập", "Ngày ký"), ("signing_date", "issue_date"), lambda r: ctx.fd(), 0.9),
            (("Nơi lập", "Địa điểm ký"), ("place_of_signing", "location"), lambda r: r.choice(CITY_SIGN), 0.7),
        ], used)
        ga = Group(pair[0], ("party_a", "employer", "lessor", "seller"), party_fields(rng, ctx))
        gb = Group(pair[1], ("party_b", "employee", "lessee", "buyer"), party_fields(rng, ctx))
        bottom = build_fields(rng, [
            (("Thời hạn", "Thời hạn HĐ"), ("duration", "contract_term"), lambda r: r.choice([f"{r.choice([3, 6, 12, 24, 36])} tháng", "Không xác định thời hạn", f"{r.randint(1, 5)} năm"]), 0.85),
            (val_lb, ("contract_value", "amount", "salary"), lambda r: ctx.m(V.money_amount(r, 3_000_000, 500_000_000, 500_000)), 0.9),
            (("Ngày hiệu lực", "Ngày bắt đầu"), ("effective_date", "start_date"), lambda r: ctx.fd(), 0.4),
            (("HTTT", "Hình thức thanh toán"), ("payment_method",), lambda r: r.choice(["Chuyển khoản", "Tiền mặt", "TM/CK"]), 0.35),
        ], used) + cross(rng, used)
        items = hf + top + [ga, gb] + bottom
        dis = ["witness_name", "notary_number", "insurance_number", "bank_account_number"]
    else:  # văn bản nhân sự một người
        title = rng.choice(["ĐƠN XIN NGHỈ PHÉP", "QUYẾT ĐỊNH BỔ NHIỆM", "GIẤY ĐỀ NGHỊ TẠM ỨNG", "PHIẾU ĐÁNH GIÁ NHÂN SỰ",
                            "QUYẾT ĐỊNH TĂNG LƯƠNG", "GIẤY XÁC NHẬN CÔNG TÁC"])
        items = hf + build_fields(rng, [
            (("Số văn bản", "Số QĐ", "Số"), ("document_number", "decision_number"), doc_code, 0.85),
            (("Ngày lập",), ("issue_date", "date"), lambda r: ctx.fd(), 0.9),
            (("Họ và tên", "Họ tên"), ("full_name", "employee_name"), name, 1.0),
            (("Mã NV", "Mã nhân viên"), ("employee_id",), lambda r: f"NV{r.randint(100, 99999):05d}", 0.6),
            (("Phòng ban / Bộ phận", "Phòng ban", "Bộ phận"), ("department",), lambda r: r.choice(DEPTS), 0.8),
            (("Chức vụ", "Chức danh"), ("position", "job_title"), lambda r: r.choice(POSITIONS), 0.7),
            (("Từ ngày",), ("start_date", "from_date"), lambda r: ctx.fd(), 0.5),
            (("Đến ngày",), ("end_date", "to_date"), lambda r: ctx.fd(), 0.5),
            (("Số tiền", "Mức lương mới", "Số tiền đề nghị"), ("amount", "salary"), lambda r: ctx.m(V.money_amount(r, 1_000_000, 50_000_000, 100_000)), 0.45),
            (("Lý do", "Nội dung"), ("reason", "content"), lambda r: r.choice(["Việc gia đình", "Nghỉ phép năm", "Công tác tại chi nhánh Đà Nẵng",
                                                                          "Hoàn thành xuất sắc nhiệm vụ", "Tạm ứng chi phí công tác"]), 0.7),
            (("Người duyệt", "Trưởng bộ phận"), ("approver_name", "manager"), lambda r: name(r) if r.random() < 0.6 else None, 0.5),
        ], used) + cross(rng, used)
        if rng.random() < 0.35:
            crit = rng.sample(["Chuyên môn", "Thái độ", "Chuyên cần", "Kỹ năng mềm", "Tuân thủ nội quy", "Hiệu suất"], rng.randint(3, 5))
            rows = [{"stt": str(i + 1), "name": c, "diem": f"{rng.randint(5, 10)}", "xl": rng.choice(["Tốt", "Khá", "Đạt", "Xuất sắc"])} for i, c in enumerate(crit)]
            items.append(mk_table(rng, ("Kết quả đánh giá", "Chi tiết đánh giá"), ("evaluation", "criteria"), [
                (("STT",), ("no",), "stt", False), (("Tiêu chí",), ("criterion",), "name", True),
                (("Điểm",), ("score",), "diem", True), (("Xếp loại",), ("rating",), "xl", False)], rows))
        dis = ["employee_tax_code", "insurance_number", "bank_account_number"]
    return tail(rng, ctx, "hanh_chinh", items, title, lines, None, dis, hint="contract" if rng.random() < 0.5 else "form", p_footer=0.3)


# ================================================================== 3. Y tế & giáo dục
COURSES = [("IT3170", "Thuật toán ứng dụng", 3), ("IT4040", "Học máy (Machine Learning)", 3), ("SSH1111", "Triết học Mác - Lênin", 3),
           ("IT3011", "Cấu trúc dữ liệu & Giải thuật", 3), ("MI1111", "Giải tích 1", 4), ("IT4653", "Xử lý ngôn ngữ tự nhiên", 3),
           ("MI1141", "Đại số", 4), ("PH1110", "Vật lý đại cương I", 3), ("IT3080", "Mạng máy tính", 3), ("IT3090", "Cơ sở dữ liệu", 3),
           ("EM1170", "Pháp luật đại cương", 2), ("IT3100", "Lập trình hướng đối tượng", 2), ("FL1101", "Tiếng Anh I", 3),
           ("IT4441", "Thị giác máy tính", 3), ("CO2003", "Kiến trúc máy tính", 4), ("SSH1121", "Kinh tế chính trị", 2)]
MAJORS = ["Kỹ thuật Phần mềm", "Khoa học Máy tính", "Hệ thống Thông tin", "Kế toán", "Quản trị Kinh doanh", "Điều dưỡng", "Ngôn ngữ Anh"]
LABS = [("Glucose", "mmol/L", (3.9, 6.4)), ("Ure", "mmol/L", (2.5, 7.5)), ("Creatinin", "µmol/L", (62, 120)), ("Cholesterol", "mmol/L", (3.9, 5.2)),
        ("Triglycerid", "mmol/L", (0.46, 1.88)), ("AST (GOT)", "U/L", (0, 37)), ("ALT (GPT)", "U/L", (0, 40)), ("HbA1c", "%", (4.0, 6.0)),
        ("Hồng cầu (RBC)", "T/L", (3.8, 5.5)), ("Bạch cầu (WBC)", "G/L", (4.0, 10.0)), ("Tiểu cầu (PLT)", "G/L", (150, 400)), ("Acid Uric", "µmol/L", (150, 420))]
DRUGS = ["Paracetamol 500mg", "Amoxicillin 500mg", "Vitamin C 500mg", "Omeprazol 20mg", "Loratadin 10mg", "Cefuroxim 250mg",
         "Ibuprofen 400mg", "Metformin 500mg", "Smecta", "Panadol Extra", "Alpha Choay", "Efferalgan 500mg"]


def make_y_te_giao_duc(rng):
    ctx = Ctx(rng)
    kind = rng.choice(["bang_diem", "bang_diem", "xet_nghiem", "don_thuoc", "hoc_phi"])
    lines, hf = header(rng, "yg")
    used = {normalize_key(f.label) for f in hf}
    if kind in ("bang_diem", "hoc_phi"):
        year = rng.randint(2021, 2025)
        sv = [(("MSSV", "Mã SV", "Mã số SV"), ("student_id",), lambda r: str(r.randint(2019, 2025)) + digits(r, 4), 0.95),
              (("Họ và tên", "Họ tên SV", "Sinh viên"), ("student_name", "full_name"), name, 1.0),
              (("Lớp / Ngành", "Lớp", "Ngành"), ("class_major", "major", "class"), lambda r: f"{r.choice(MAJORS)} K{year}", 0.85),
              (("Học kỳ", "HK"), ("semester",), lambda r: f"HK{r.randint(1, 2)} ({year + 1}-{year + 2})", 0.85),
              (("Khoa", "Khoa / Viện"), ("faculty",), lambda r: r.choice(["Công nghệ Thông tin", "Kinh tế", "Ngoại ngữ", "Điện - Điện tử"]), 0.25)]
        cs = rng.sample(COURSES, rng.randint(3, 7))
        if kind == "bang_diem":
            title = rng.choice(["BẢNG ĐIỂM HỌC KỲ SINH VIÊN", "BẢNG ĐIỂM HỌC TẬP", "KẾT QUẢ HỌC TẬP HỌC KỲ", "PHIẾU BÁO ĐIỂM"])
            top = build_fields(rng, sv, used)
            rows, tc_sum, acc = [], 0, 0.0
            for code, nm, tc in cs:
                qt, thi = round(rng.uniform(5, 10), 1), round(rng.uniform(4, 10), 1)
                tk = round(qt * 0.3 + thi * 0.7, 1)
                tc_sum, acc = tc_sum + tc, acc + tk * tc
                rows.append({"ma": code, "name": nm, "tc": str(tc), "qt": f"{qt:.1f}", "thi": f"{thi:.1f}", "tk": f"{tk:.1f}",
                             "chu": "A" if tk >= 8.5 else "B" if tk >= 7 else "C" if tk >= 5.5 else "D"})
            table = mk_table(rng, ("Bảng điểm chi tiết", "Kết quả học tập", "Chi tiết điểm học phần"), ("grades", "courses"), [
                (("Mã HP", "Mã học phần"), ("course_code",), "ma", False), (("Tên học phần", "Học phần", "Môn học"), ("course_name",), "name", True),
                (("TC", "Số TC", "Tín chỉ"), ("credits",), "tc", True), (("Điểm QT", "Điểm GK"), ("midterm_score", "process_score"), "qt", False),
                (("Điểm thi", "Điểm CK"), ("exam_score", "final_exam"), "thi", False), (("Điểm TK", "Tổng kết"), ("final_score", "total_score"), "tk", True),
                (("Điểm chữ",), ("letter_grade",), "chu", False)], rows)
            bottom = build_fields(rng, [
                (("Tổng số TC", "Tổng TC"), ("total_credits",), lambda r: str(tc_sum), 0.85),
                (("Điểm TB học kỳ", "ĐTB HK", "GPA học kỳ"), ("gpa", "semester_average"), lambda r: f"{acc / tc_sum:.2f}", 0.9),
                (("Xếp loại",), ("classification", "rank"), lambda r: r.choice(["Giỏi", "Khá", "Trung bình", "Xuất sắc"]), 0.4),
            ], used)
            dis = ["advisor_name", "scholarship_status", "cumulative_gpa"]
        else:
            title = rng.choice(["BIÊN LAI THU HỌC PHÍ", "PHIẾU THU HỌC PHÍ", "THÔNG BÁO HỌC PHÍ"])
            top = build_fields(rng, [(("Số biên lai", "Số BL", "Mã phiếu"), ("receipt_number",), doc_code, 0.9),
                                     (("Ngày thu", "Ngày lập"), ("payment_date", "issue_date"), lambda r: ctx.fd(), 0.9)] + sv, used)
            rows, tot = [], 0
            for i, (code, nm, tc) in enumerate(cs):
                amt = tc * rng.choice([450000, 520000, 615000, 700000])
                tot += amt
                rows.append({"stt": str(i + 1), "ma": code, "name": nm, "tc": str(tc), "tien": ctx.m(amt)})
            table = mk_table(rng, ("Chi tiết khoản thu", "Chi tiết học phí", "Danh sách học phần đăng ký"), ("fee_items", "courses"), [
                (("STT",), ("no",), "stt", False), (("Mã HP",), ("course_code",), "ma", False), (("Tên học phần", "Nội dung"), ("course_name", "description"), "name", True),
                (("TC", "Số TC"), ("credits",), "tc", False), (("Số tiền", "Thành tiền"), ("amount",), "tien", True)], rows)
            shown, valid = printed(rng, tot)
            bottom = build_fields(rng, [(("Tổng tiền", "Tổng cộng", "Tổng học phí"), ("total_amount",), lambda r: ctx.m(shown), 1.0),
                                        (("HTTT", "Hình thức nộp"), ("payment_method",), lambda r: r.choice(PAY), 0.6)], used)
            return tail(rng, ctx, "y_te_giao_duc", hf + top + [table] + bottom + cross(rng, used), title, lines, valid,
                        ["scholarship_amount", "bank_swift_code"])
    elif kind == "xet_nghiem":
        title = rng.choice(["PHIẾU KẾT QUẢ XÉT NGHIỆM", "KẾT QUẢ XÉT NGHIỆM SINH HÓA", "PHIẾU XÉT NGHIỆM HUYẾT HỌC"])
        top = build_fields(rng, [
            (("Mã BN", "PID", "Mã bệnh nhân"), ("patient_id",), lambda r: f"BN{r.randint(10 ** 6, 10 ** 8)}", 0.9),
            (("Họ và tên", "Họ tên BN", "Bệnh nhân"), ("patient_name", "full_name"), name, 1.0),
            (("Năm sinh", "Tuổi"), ("birth_year", "age"), lambda r: str(r.randint(1950, 2015)), 0.8),
            (("Giới tính",), ("gender", "sex"), lambda r: r.choice(["Nam", "Nữ"]), 0.8),
            (("Địa chỉ",), ("address",), body_address, 0.4),
            (("Bác sĩ chỉ định", "BS chỉ định"), ("ordering_doctor", "doctor_name"), lambda r: "BS. " + name(r), 0.7),
            (("Ngày lấy mẫu", "Ngày XN"), ("sample_date", "test_date"), lambda r: ctx.fd(), 0.8),
            (("Chẩn đoán",), ("diagnosis",), lambda r: r.choice(["Theo dõi đái tháo đường", "Khám sức khỏe định kỳ", "Rối loạn mỡ máu", "Viêm dạ dày"]), 0.5),
        ], used)
        rows = []
        for nm, unit, (lo, hi) in rng.sample(LABS, rng.randint(3, 8)):
            v = rng.uniform(lo * 0.7, hi * 1.3)
            fmt = (lambda x: f"{x:.0f}") if hi > 50 else (lambda x: f"{x:.1f}" if hi > 9 else f"{x:.2f}")
            rows.append({"name": nm, "kq": fmt(v), "dv": unit, "ref": f"{fmt(lo)} - {fmt(hi)}", "stt": ""})
        for i, r in enumerate(rows):
            r["stt"] = str(i + 1)
        table = mk_table(rng, ("Kết quả xét nghiệm", "Chi tiết kết quả", "Bảng kết quả"), ("results", "test_results"), [
            (("STT",), ("no",), "stt", False), (("Tên xét nghiệm", "Chỉ số", "Xét nghiệm"), ("test_name",), "name", True),
            (("Kết quả",), ("result", "value"), "kq", True), (("Đơn vị", "ĐV"), ("unit",), "dv", False),
            (("Trị số bình thường", "CSBT", "Khoảng tham chiếu"), ("reference_range",), "ref", False)], rows)
        bottom = build_fields(rng, [(("Kết luận", "Nhận xét"), ("conclusion",), lambda r: r.choice(["Bình thường", "Cần tái khám sau 1 tháng", "Tăng đường huyết nhẹ"]), 0.4),
                                    (("KTV thực hiện", "Người thực hiện"), ("technician",), name, 0.4)], used)
        dis = ["insurance_card_number", "room_number", "bank_swift_code"]
    else:
        title = rng.choice(["ĐƠN THUỐC", "TOA THUỐC", "ĐƠN THUỐC BẢO HIỂM Y TẾ"])
        top = build_fields(rng, [
            (("Mã BN", "Mã số"), ("patient_id",), lambda r: f"BN{r.randint(10 ** 6, 10 ** 8)}", 0.6),
            (("Họ và tên", "Họ tên BN"), ("patient_name", "full_name"), name, 1.0),
            (("Tuổi", "Năm sinh"), ("age", "birth_year"), lambda r: str(r.randint(1, 90)), 0.8),
            (("Giới tính",), ("gender",), lambda r: r.choice(["Nam", "Nữ"]), 0.7),
            (("Số thẻ BHYT", "Mã BHYT"), ("insurance_card_number",), lambda r: "DN" + digits(r, 13), 0.35),
            (("Chẩn đoán",), ("diagnosis",), lambda r: r.choice(["Viêm họng cấp", "Cảm cúm", "Viêm dạ dày", "Tăng huyết áp", "Viêm mũi dị ứng"]), 0.9),
            (("Ngày khám", "Ngày kê đơn"), ("visit_date", "prescription_date"), lambda r: ctx.fd(), 0.9),
        ], used)
        rows = [{"stt": str(i + 1), "name": d, "sl": str(rng.choice([6, 10, 14, 20, 30])), "dvt": rng.choice(["Viên", "Gói", "Chai", "Ống"]),
                 "cd": rng.choice(["Uống 2 lần/ngày sau ăn", "Ngày uống 3 lần, mỗi lần 1 viên", "Uống trước khi ngủ", "Sáng 1 viên, tối 1 viên"])}
                for i, d in enumerate(rng.sample(DRUGS, rng.randint(2, 5)))]
        table = mk_table(rng, ("Chi tiết đơn thuốc", "Danh sách thuốc", "Thuốc điều trị"), ("medications", "drugs"), [
            (("STT",), ("no",), "stt", False), (("Tên thuốc", "Thuốc"), ("drug_name",), "name", True), (("SL", "Số lượng"), ("quantity",), "sl", True),
            (("ĐVT", "DVT"), ("unit",), "dvt", False), (("Cách dùng", "Liều dùng"), ("dosage", "usage"), "cd", False)], rows)
        bottom = build_fields(rng, [(("Bác sĩ điều trị", "Bác sĩ"), ("doctor_name",), lambda r: "BS. " + name(r), 0.8),
                                    (("Tái khám", "Hẹn tái khám"), ("follow_up_date",), lambda r: ctx.fd(), 0.4)], used)
        dis = ["pharmacy_name", "bank_swift_code", "room_number"]
    return tail(rng, ctx, "y_te_giao_duc", hf + top + [table] + bottom + cross(rng, used), title, lines, None, dis, p_footer=0.3)


# ================================================================== 4. Tài chính / ngân hàng / tiện ích
def make_tai_chinh(rng):
    ctx = Ctx(rng)
    kind = rng.choice(["unc", "unc", "tien_ich", "sao_ke"])
    lines, hf = header(rng, "tc", p_none=0.35 if kind == "unc" else 0.1)
    used = {normalize_key(f.label) for f in hf}
    if kind in ("unc", "sao_ke"):
        title = rng.choice(["ỦY NHIỆM CHI NGÂN HÀNG", "ỦY NHIỆM CHI", "GIẤY BÁO NỢ", "PHIẾU CHUYỂN TIỀN"] if kind == "unc"
                           else ["SAO KÊ TÀI KHOẢN", "BẢNG KÊ GIAO DỊCH", "XÁC NHẬN GIAO DỊCH"])
        top = build_fields(rng, [
            (("Mã GD", "Mã giao dịch", "Số GD", "Số bút toán"), ("transaction_id", "reference_number"), doc_code, 0.95),
            (("Ngày GD", "Ngày giao dịch", "Ngày lập"), ("transaction_date", "date"), lambda r: ctx.fd(), 0.95),
            (("Chủ tài khoản / KH", "Chủ TK", "Tên KH", "Chủ tài khoản"), ("account_holder", "customer_name"), name, 0.95),
            (("Số TK / Mã KH", "Số tài khoản", "Số TK"), ("account_number", "customer_id"), lambda r: digits(r, r.choice([10, 12, 13])), 0.9),
            (("Ngân hàng", "Tại NH"), ("bank_name",), lambda r: r.choice(V.NGANHANG), 0.35),
            (("Người hưởng", "Đơn vị thụ hưởng"), ("beneficiary_name",), lambda r: name(r) if r.random() < 0.6 else V.company(r), 0.35),
            (("Nội dung", "Diễn giải"), ("description", "content"), lambda r: r.choice([f"Cước dịch vụ tháng {r.randint(1, 12)}/{r.randint(2024, 2026)}",
                                                                                     "Thanh toán hóa đơn tiền điện", "Chuyển tiền học phí", "Thanh toán tiền hàng theo HĐ",
                                                                                     "Trả nợ vay kỳ 03", "Phí thường niên thẻ"]), 0.8),
        ], used)
        n = rng.randint(2, 7)
        rows, tot = [], 0
        for i in range(n):
            amt = V.money_amount(rng, 100_000, 5_000_000, 100_000)
            tot += amt
            rows.append({"stt": str(i + 1), "name": f"Giao dịch #{i + 1}" if rng.random() < 0.6 else rng.choice(["Chuyển tiền", "Thanh toán QR", "Phí SMS", "Rút tiền ATM", "Nạp tiền"]),
                         "ngay": ctx.d(), "loai": rng.choice(["Chuyển khoản", "Thanh toán", "Phí DV", "Rút tiền", "Nạp tiền"]), "tien": ctx.m(amt)})
        table = mk_table(rng, ("Chi tiết phát sinh", "Chi tiết giao dịch", "Lịch sử giao dịch"), ("transactions", "details"), [
            (("STT",), ("no",), "stt", False), (("Nội dung", "Diễn giải", "Mô tả"), ("description",), "name", True),
            (("Ngày", "Ngày GD"), ("date",), "ngay", True), (("Loại", "Loại GD"), ("type",), "loai", False),
            (("Số tiền", "Số tiền (VNĐ)"), ("amount",), "tien", True)], rows)
        fee = V.money_amount(rng, 5_000, 50_000, 1_000) if rng.random() < 0.45 else 0
        shown, valid = printed(rng, tot + fee, step=100_000)
        bottom = [Field(rng.choice(["Phí GD", "Phí giao dịch", "Phí DV"]), ctx.m(fee) if fee else None, ("transaction_fee", "fee"))] if rng.random() < 0.75 else []
        bottom.append(Field(rng.choice(["Tổng tiền", "Tổng cộng", "Tổng số tiền"]), ctx.m(shown), ("total_amount", "total")))
        dis = ["bank_swift_code", "branch_code", "exchange_rate", "approver_name"]
    else:
        svc = rng.choice(["ĐIỆN", "NƯỚC", "INTERNET", "VIỄN THÔNG"])
        title = rng.choice([f"HÓA ĐƠN TIỀN {svc}" if svc in ("ĐIỆN", "NƯỚC") else f"HÓA ĐƠN CƯỚC {svc}", f"THÔNG BÁO CƯỚC {svc}"])
        old = rng.randint(100, 30000)
        use = rng.randint(5, 600)
        top = build_fields(rng, [
            (("Mã KH", "Mã khách hàng", "Số TK / Mã KH"), ("customer_id", "customer_code"), lambda r: r.choice(["PE", "NV", "KH", ""]) + digits(r, 10), 0.95),
            (("Tên KH", "Khách hàng", "Chủ hộ"), ("customer_name",), name, 0.95),
            (("Địa chỉ", "Địa chỉ sử dụng"), ("address", "service_address"), body_address, 0.7),
            (("Kỳ hóa đơn", "Kỳ"), ("billing_period",), lambda r: f"Tháng {r.randint(1, 12):02d}/{r.randint(2024, 2026)}", 0.9),
            (("Chỉ số cũ",), ("previous_reading",), lambda r: str(old), 0.6 if svc in ("ĐIỆN", "NƯỚC") else 0),
            (("Chỉ số mới",), ("current_reading",), lambda r: str(old + use), 0.6 if svc in ("ĐIỆN", "NƯỚC") else 0),
            (("Hạn thanh toán", "Hạn TT"), ("due_date",), lambda r: ctx.fd(), 0.6),
        ], used)
        rows, tot = [], 0
        names = [f"Bậc {i + 1}" for i in range(rng.randint(2, 5))] if svc in ("ĐIỆN", "NƯỚC") else rng.sample(
            ["Cước thuê bao", "Cước gọi nội mạng", "Cước data 4G", "Gói Internet 150Mbps", "Phí truyền hình", "Cước SMS"], rng.randint(2, 4))
        for i, nm in enumerate(names):
            q, p = rng.randint(1, 100), rng.choice([1806, 1866, 2167, 2729, 3050, 3151, 6700, 12100, 15900])
            amt = q * p if svc in ("ĐIỆN", "NƯỚC") else V.money_amount(rng, 20_000, 300_000)
            tot += amt
            rows.append({"stt": str(i + 1), "name": nm, "sl": str(q), "dg": ctx.m(p), "tien": ctx.m(amt)})
        cols = [(("STT",), ("no",), "stt", False), (("Nội dung", "Bậc / Dịch vụ", "Khoản mục"), ("item", "tier"), "name", True)]
        if svc in ("ĐIỆN", "NƯỚC"):
            cols += [(("Sản lượng", "SL", "Số kWh" if svc == "ĐIỆN" else "Số m3"), ("usage", "quantity"), "sl", True), (("Đơn giá", "DG"), ("unit_price",), "dg", False)]
        cols.append((("Thành tiền", "Số tiền"), ("amount",), "tien", True))
        table = mk_table(rng, ("Chi tiết tiêu thụ", "Chi tiết cước", "Bảng tính tiền"), ("usage_details", "charges"), cols, rows)
        vat = tot * 8 // 100
        shown, valid = printed(rng, tot + vat, step=1)
        bottom = [Field(rng.choice(["Thuế GTGT (8%)", "VAT", "Thuế GTGT"]), ctx.m(vat), ("vat_amount",)),
                  Field(rng.choice(["Tổng thanh toán", "Tổng cộng", "Tổng tiền"]), ctx.m(shown), ("total_amount",))]
        dis = ["meter_serial", "contract_number", "bank_swift_code"]
    return tail(rng, ctx, "tai_chinh", hf + top + cross(rng, used) + [table] + bottom, title, lines, valid, dis)


# ================================================================== 5. Logistics / vận tải / kỹ thuật
EQUIP = ["Van áp suất", "Động cơ chính", "Cảm biến nhiệt", "Bơm thủy lực", "Hệ thống làm mát", "Bộ lọc gió", "Băng tải số 2",
         "Tủ điện điều khiển", "Máy nén khí", "Dây curoa", "Ổ bi trục chính", "Đồng hồ áp suất", "Hệ thống phanh", "Lốp xe"]
CARGO = [("Thùng carton linh kiện", "kg"), ("Máy in văn phòng", "cái"), ("Vải cuộn", "cuộn"), ("Pallet gạch men", "pallet"),
         ("Thiết bị y tế", "thùng"), ("Hàng điện tử", "thùng"), ("Phụ tùng ô tô", "kiện"), ("Nông sản sấy khô", "bao")]
ROUTES = ["TP.HCM - Đà Nẵng", "Hà Nội - Hải Phòng", "Bình Dương - Cần Thơ", "Đà Nẵng - Huế", "TP.HCM - Vũng Tàu", "Hà Nội - Lào Cai"]


def make_logistics(rng):
    ctx = Ctx(rng)
    lines, hf = header(rng, "lg")
    used = {normalize_key(f.label) for f in hf}
    title = rng.choice(["BIÊN BẢN BẢO TRÌ THIẾT BỊ", "PHIẾU GIAO NHẬN HÀNG HÓA", "VẬN ĐƠN", "PHIẾU XUẤT KHO", "BIÊN BẢN NGHIỆM THU KỸ THUẬT",
                        "LỆNH ĐIỀU ĐỘNG XE", "PHIẾU NHẬP KHO", "BIÊN BẢN KIỂM TRA XE"])
    top = build_fields(rng, [
        (("Mã phiếu", "Số phiếu", "Mã vận đơn", "Số lệnh"), ("document_number", "waybill_number", "order_id"), doc_code, 0.95),
        (("Ngày lập", "Ngày giao", "Ngày thực hiện"), ("issue_date", "date"), lambda r: ctx.fd(), 0.95),
        (("Người gửi / Bộ phận", "Người gửi", "Bộ phận", "Đơn vị yêu cầu"), ("sender", "department"), name, 0.8),
        (("Người nhận / Điểm đến", "Người nhận", "Điểm đến", "Nơi nhận"), ("receiver", "destination"),
         lambda r: name(r) if r.random() < 0.6 else r.choice(["Kho Tân Bình", "Chi nhánh Đà Nẵng", "Nhà máy Bình Dương", "Cảng Cát Lái"]), 0.75),
        (("SĐT liên hệ", "SĐT", "Điện thoại"), ("contact_phone", "phone"), phone10, 0.7),
        (("Biển số xe", "Số xe"), ("license_plate", "vehicle_number"), lambda r: f"{r.randint(11, 99)}{r.choice('ABCDEFGHK')}-{r.randint(100, 999)}.{r.randint(10, 99)}", 0.35),
        (("Tài xế", "Lái xe"), ("driver_name",), name, 0.3),
        (("Tuyến đường", "Lộ trình"), ("route",), lambda r: r.choice(ROUTES), 0.3),
        (("Kỹ thuật viên", "KTV phụ trách"), ("technician",), name, 0.35),
        (("Tên thiết bị", "Thiết bị"), ("equipment_name",), lambda r: r.choice(["Máy nén khí Atlas Copco GA22", "Xe nâng Toyota 2.5T", "Máy phát điện Denyo 100kVA",
                                                                              "Hệ thống HVAC tầng 3", "Xe tải Hino 8T"]), 0.3),
        (("Ghi chú",), ("note", "remarks"), lambda r: r.choice(["Hàng dễ vỡ - Xin nhẹ tay", "Kiểm tra định kỳ quý III", "Giao trong giờ hành chính",
                                                            "Thiết bị hoạt động ổn định", "Cần thay thế trong tháng tới"]), 0.6),
    ], used) + cross(rng, used)
    n = rng.randint(2, 7)
    if "BẢO TRÌ" in title or "NGHIỆM THU" in title or "KIỂM TRA" in title or rng.random() < 0.3:
        rows = [{"stt": str(i + 1), "name": rng.choice(EQUIP), "kq": rng.choice(["Đạt", "Đạt", "Đạt", "Không đạt", "Cần theo dõi"]),
                 "gc": rng.choice(["Bình thường", "Bình thường", "Đã vệ sinh", "Thay mới", "Siết lại", "-"])} for i in range(n)]
        table = mk_table(rng, ("Chi tiết danh sách", "Hạng mục kiểm tra", "Chi tiết bảo trì", "Danh mục kiểm tra"), ("checklist", "items"), [
            (("STT",), ("no",), "stt", False), (("Hạng mục", "Hạng mục kiểm tra", "Bộ phận"), ("item", "component"), "name", True),
            (("Kết quả", "Tình trạng"), ("result", "status"), "kq", True), (("Ghi chú",), ("note",), "gc", False)], rows)
    else:
        rows = []
        for i in range(n):
            nm, unit = rng.choice(CARGO)
            rows.append({"stt": str(i + 1), "name": nm, "dvt": unit, "sl": str(rng.randint(1, 50)),
                         "kg": f"{rng.randint(1, 900)}" + (f",{rng.randint(1, 9)}" if rng.random() < 0.3 else ""), "gc": rng.choice(["", "Nguyên đai", "Hàng dễ vỡ", "Đủ"]) or None})
        table = mk_table(rng, ("Chi tiết danh sách", "Danh sách hàng gửi", "Chi tiết hàng hóa", "Danh mục xuất kho"), ("items", "cargo"), [
            (("STT",), ("no",), "stt", False), (("Tên hàng", "Mô tả hàng hóa"), ("item_name", "description"), "name", True),
            (("ĐVT", "DVT"), ("unit",), "dvt", False), (("SL", "Số lượng"), ("quantity",), "sl", True),
            (("Trọng lượng (kg)", "KL (kg)"), ("weight_kg", "weight"), "kg", False), (("Ghi chú",), ("note",), "gc", False)], rows)
    bottom = build_fields(rng, [(("Phí vận chuyển", "Cước phí"), ("shipping_fee",), lambda r: ctx.m(V.money_amount(r, 50_000, 5_000_000)), 0.25),
                                (("Người kiểm tra", "Người xác nhận"), ("inspector", "confirmed_by"), lambda r: name(r) if r.random() < 0.7 else None, 0.3)], used)
    return tail(rng, ctx, "logistics", hf + top + [table] + bottom, title, lines, None,
                ["vehicle_capacity", "insurance_number", "bank_swift_code", "approver_name"], p_footer=0.35)


NEW_DOMAINS = {
    "btc_thuong_mai": make_thuong_mai,
    "btc_hanh_chinh": make_hanh_chinh,
    "btc_y_te_giao_duc": make_y_te_giao_duc,
    "btc_tai_chinh": make_tai_chinh,
    "btc_logistics": make_logistics,
}
