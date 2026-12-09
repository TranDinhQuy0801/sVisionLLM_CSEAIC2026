"""Bộ sinh giá trị tiếng Việt (tên, địa chỉ, công ty, số tiền, ngày, mã số...).

Mọi hàm nhận `rng: random.Random` để tái lập được theo seed. Không gọi mạng, không dùng LLM.
"""
from __future__ import annotations

import random

HO = ["Nguyễn", "Trần", "Lê", "Phạm", "Hoàng", "Huỳnh", "Phan", "Vũ", "Võ", "Đặng", "Bùi", "Đỗ",
      "Hồ", "Ngô", "Dương", "Lý", "Trương", "Đinh", "Lâm", "Mai", "Tạ", "Châu", "Quách", "Thái"]
DEM_NAM = ["Văn", "Hữu", "Đức", "Minh", "Quốc", "Thanh", "Công", "Gia", "Tuấn", "Đình", "Xuân", "Hoàng"]
DEM_NU = ["Thị", "Ngọc", "Thu", "Thanh", "Mỹ", "Kim", "Phương", "Bảo", "Diệu", "Hồng", "Khánh", "Minh"]
TEN_NAM = ["An", "Bình", "Cường", "Dũng", "Đạt", "Hải", "Hiếu", "Hoàng", "Huy", "Khang", "Khoa", "Long",
           "Minh", "Nam", "Phong", "Phúc", "Quân", "Quý", "Sơn", "Tài", "Thắng", "Thịnh", "Trí", "Tùng",
           "Việt", "Vinh", "Thọ", "Lộc", "Nghĩa", "Tâm"]
TEN_NU = ["Anh", "Châu", "Chi", "Dung", "Giang", "Hà", "Hạnh", "Hằng", "Hoa", "Hương", "Lan", "Linh",
          "Mai", "My", "Nga", "Ngân", "Nhung", "Oanh", "Phương", "Quyên", "Thảo", "Trang", "Trinh",
          "Uyên", "Vân", "Vy", "Yến", "Tuyết", "Loan", "Ngọc"]

DUONG = ["Nguyễn Huệ", "Lê Lợi", "Hai Bà Trưng", "Trần Hưng Đạo", "Lý Thường Kiệt", "Nguyễn Trãi",
         "Điện Biên Phủ", "Cách Mạng Tháng Tám", "Võ Văn Tần", "Pasteur", "Nam Kỳ Khởi Nghĩa",
         "Lê Duẩn", "Phan Đình Phùng", "Bạch Đằng", "Hoàng Văn Thụ", "Nguyễn Văn Linh", "Lạc Long Quân",
         "Tô Hiến Thành", "Lý Tự Trọng", "Trường Chinh", "Âu Cơ", "Phạm Văn Đồng", "Nguyễn Thị Minh Khai",
         "Hùng Vương", "Quang Trung", "Bà Triệu", "Kim Mã", "Cầu Giấy", "Xuân Thủy", "Tôn Đức Thắng"]
PHUONG = ["Phường Bến Nghé", "Phường Tân Định", "Phường 7", "Phường 12", "Phường Đa Kao",
          "Phường Hòa Cường", "Phường Láng Hạ", "Phường Dịch Vọng", "Phường Thảo Điền",
          "Phường Tân Phong", "Phường An Khánh", "Phường Thạch Thang", "Xã Tân Thông Hội", "Xã Phước Kiển"]
QUAN = ["Quận 1", "Quận 3", "Quận 5", "Quận 7", "Quận 10", "Quận Bình Thạnh", "Quận Tân Bình",
        "TP. Thủ Đức", "Quận Hải Châu", "Quận Cầu Giấy", "Quận Đống Đa", "Quận Ba Đình",
        "Quận Ninh Kiều", "Huyện Củ Chi", "Huyện Nhà Bè", "Quận Thanh Khê"]
TINH = ["TP. Hồ Chí Minh", "Hà Nội", "Đà Nẵng", "Cần Thơ", "Hải Phòng", "Bình Dương", "Đồng Nai",
        "Khánh Hòa", "Thừa Thiên Huế", "Quảng Ninh", "Lâm Đồng", "Bà Rịa - Vũng Tàu"]

CTY_LOAI = ["CÔNG TY TNHH", "CÔNG TY CỔ PHẦN", "CÔNG TY TNHH MTV", "DOANH NGHIỆP TƯ NHÂN"]
CTY_LINHVUC = ["THƯƠNG MẠI", "DỊCH VỤ", "XÂY DỰNG", "BẤT ĐỘNG SẢN", "VẬN TẢI", "CÔNG NGHỆ",
               "THỰC PHẨM", "SẢN XUẤT", "XUẤT NHẬP KHẨU", "TƯ VẤN", "DƯỢC PHẨM", "GIÁO DỤC"]
CTY_TEN = ["MINH AN", "PHÚC LỘC", "HƯNG THỊNH", "THÀNH ĐẠT", "AN KHANG", "VIỆT TIẾN", "SAO MAI",
           "ĐẠI PHÁT", "HOÀNG GIA", "TÂN TIẾN", "NAM PHONG", "BẢO NGỌC", "KIM LONG", "TRƯỜNG SƠN",
           "ĐÔNG Á", "THIÊN PHÚ", "BÌNH MINH", "HẢI ĐĂNG", "GIA HUY", "PHƯƠNG NAM", "ÁNH DƯƠNG"]
CUAHANG_LOAI = ["SIÊU THỊ", "CỬA HÀNG", "TẠP HÓA", "NHÀ THUỐC", "CÀ PHÊ", "QUÁN", "MINIMART", "NHÀ HÀNG"]

NGANHANG = ["Vietcombank", "Techcombank", "BIDV", "VietinBank", "ACB", "MB Bank", "Sacombank",
            "TPBank", "VPBank", "Agribank", "SHB", "HDBank"]


def person(rng: random.Random, gender: str | None = None) -> str:
    g = gender or rng.choice("MF")
    if g == "M":
        return f"{rng.choice(HO)} {rng.choice(DEM_NAM)} {rng.choice(TEN_NAM)}"
    return f"{rng.choice(HO)} {rng.choice(DEM_NU)} {rng.choice(TEN_NU)}"


def street_address(rng: random.Random) -> str:
    no = rng.choice([str(rng.randint(1, 350)), f"{rng.randint(1, 200)}/{rng.randint(1, 40)}",
                     f"{rng.randint(1, 99)}A", f"Số {rng.randint(1, 300)}"])
    return f"{no} {rng.choice(DUONG)}"


def address(rng: random.Random, parts: int | None = None) -> str:
    parts = parts or rng.choice([2, 3, 4])
    seq = [street_address(rng), rng.choice(PHUONG), rng.choice(QUAN), rng.choice(TINH)]
    if parts == 2:
        seq = [seq[0], seq[2]]
    elif parts == 3:
        seq = [seq[0], seq[2], seq[3]]
    return ", ".join(seq)


def company(rng: random.Random) -> str:
    return f"{rng.choice(CTY_LOAI)} {rng.choice(CTY_LINHVUC)} {rng.choice(CTY_TEN)}"


def shop(rng: random.Random, kind: str | None = None) -> str:
    return f"{kind or rng.choice(CUAHANG_LOAI)} {rng.choice(CTY_TEN)}"


def phone(rng: random.Random) -> str:
    pre = rng.choice(["090", "091", "093", "097", "098", "032", "035", "070", "076", "083", "088", "028", "024"])
    body = "".join(str(rng.randint(0, 9)) for _ in range(7))
    style = rng.random()
    if style < 0.5:
        return pre + body
    if style < 0.8:
        return f"{pre}{body[:1]} {body[1:4]} {body[4:]}"
    return f"{pre}.{body[:3]}.{body[3:]}"


def tax_code(rng: random.Random) -> str:
    s = "0" + "".join(str(rng.randint(0, 9)) for _ in range(9))
    return s if rng.random() < 0.85 else s + "-" + f"{rng.randint(1, 999):03d}"


def id_card(rng: random.Random) -> str:
    return "0" + "".join(str(rng.randint(0, 9)) for _ in range(11))


def bank_account(rng: random.Random) -> str:
    return "".join(str(rng.randint(0, 9)) for _ in range(rng.choice([10, 12, 13, 14])))


def code(rng: random.Random, prefix: str = "", digits: int = 5) -> str:
    return f"{prefix}{rng.randint(0, 10 ** digits - 1):0{digits}d}"


def email(rng: random.Random, name: str | None = None) -> str:
    import unicodedata
    base = name or person(rng)
    s = unicodedata.normalize("NFD", base.lower().replace("đ", "d"))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn" and c.isalnum())
    return f"{s[:12]}{rng.randint(1, 99)}@{rng.choice(['gmail.com', 'yahoo.com', 'outlook.com', 'company.vn'])}"


# ---------------- Tiền & ngày ----------------

class MoneyFmt:
    """Một kiểu định dạng tiền dùng nhất quán trong 1 tài liệu."""

    STYLES = [
        ("{:,}", " đ"), ("{:,}", "đ"), ("{:,}", " VNĐ"), ("{:,}", " VND"), ("{:,}", ""),
        ("dot", " đ"), ("dot", "đ"), ("dot", " VNĐ"), ("dot", ""),
    ]

    def __init__(self, rng: random.Random):
        self.sep, self.unit = rng.choice(self.STYLES)

    def __call__(self, amount: int, unit: bool = True) -> str:
        s = f"{amount:,}"
        if self.sep == "dot":
            s = s.replace(",", ".")
        return s + (self.unit if unit else "")


def money_amount(rng: random.Random, lo: int, hi: int, step: int = 1000) -> int:
    return rng.randrange(lo // step, hi // step + 1) * step


class DateFmt:
    STYLES = ["%d/%m/%Y", "%d-%m-%Y", "%d/%m/%y", "%d.%m.%Y", "long"]

    def __init__(self, rng: random.Random):
        self.style = rng.choice(self.STYLES)

    def __call__(self, d) -> str:
        if self.style == "long":
            return f"ngày {d.day:02d} tháng {d.month:02d} năm {d.year}"
        return d.strftime(self.style)


def rand_date(rng: random.Random, start_year: int = 2023, end_year: int = 2026):
    import datetime as dt
    start = dt.date(start_year, 1, 1).toordinal()
    end = dt.date(end_year, 12, 28).toordinal()
    return dt.date.fromordinal(rng.randint(start, end))


def rand_time(rng: random.Random) -> str:
    return f"{rng.randint(6, 22):02d}:{rng.randint(0, 59):02d}"


NUM_WORDS = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]


def amount_in_words(n: int) -> str:
    """Đọc số tiền thành chữ (đủ dùng cho chứng từ; không cần hoàn hảo ngữ pháp)."""
    if n == 0:
        return "Không đồng"
    units = ["", " nghìn", " triệu", " tỷ"]
    groups = []
    while n > 0:
        groups.append(n % 1000)
        n //= 1000
    words = []
    for i in range(len(groups) - 1, -1, -1):
        g = groups[i]
        if g == 0:
            continue
        h, t, u = g // 100, (g // 10) % 10, g % 10
        parts = []
        if h or i < len(groups) - 1:
            parts.append(f"{NUM_WORDS[h]} trăm")
        if t == 0 and u and (h or i < len(groups) - 1):
            parts.append("lẻ")
        if t == 1:
            parts.append("mười")
        elif t > 1:
            parts.append(f"{NUM_WORDS[t]} mươi")
        if u:
            if u == 5 and t > 0:
                parts.append("lăm")
            elif u == 1 and t > 1:
                parts.append("mốt")
            else:
                parts.append(NUM_WORDS[u])
        words.append(" ".join(parts) + units[i])
    s = " ".join(words).strip() + " đồng"
    return s[0].upper() + s[1:]


def maybe_upper(rng: random.Random, s: str, p: float = 0.5) -> str:
    return s.upper() if rng.random() < p else s
