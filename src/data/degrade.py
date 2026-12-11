"""Mô phỏng ảnh chụp/quét thực tế: nghiêng, phối cảnh, nhiễu, mờ, JPEG, con dấu đỏ, chữ ký.

Mức độ theo `difficulty`: easy < medium < hard. Ảnh negative (trắng/mờ hoàn toàn) do
`make_negative` sinh ra. Con dấu/chữ ký là nhiễu (Luật 4: bỏ qua), không ảnh hưởng nhãn.
"""
from __future__ import annotations

import io
import math
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

try:
    import cv2
except ImportError:  # cv2 chỉ cần cho biến dạng phối cảnh
    cv2 = None

STAMP_TEXTS = ["ĐÃ THANH TOÁN", "ĐÃ KÝ", "SAO Y BẢN CHÍNH", "ĐÃ DUYỆT", "KẾ TOÁN", "GIÁM ĐỐC", "PAID"]
DESK = [(205, 200, 190), (160, 150, 140), (90, 85, 80), (225, 225, 225), (120, 130, 140)]


def _font(size: int):
    for name in ["DejaVuSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf", "LiberationSans-Bold.ttf",
                 "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _ri(rng: random.Random, lo: int, hi: int) -> int:
    """randint an toàn: ảnh hẹp (hóa đơn in nhiệt) có thể làm hi < lo → lấy hi (dấu nằm sát mép)."""
    hi = max(0, hi)
    return rng.randint(min(lo, hi), hi)


def stamp(rng: random.Random, img: Image.Image, hard: bool) -> Image.Image:
    w, h = img.size
    r = int(min(w, h) * rng.uniform(0.09, 0.16)) or 20
    layer = Image.new("RGBA", (2 * r + 8, 2 * r + 8), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    col = (rng.randint(190, 225), rng.randint(20, 60), rng.randint(30, 70), int(255 * rng.uniform(0.55, 0.8)))
    c = r + 4
    d.ellipse([c - r, c - r, c + r, c + r], outline=col, width=max(2, r // 14))
    d.ellipse([c - int(r * .78), c - int(r * .78), c + int(r * .78), c + int(r * .78)], outline=col, width=max(1, r // 22))
    txt = rng.choice(STAMP_TEXTS)
    f = _font(max(8, r // 4))
    tw = d.textlength(txt, font=f)
    d.text((c - tw / 2, c - r // 6), txt, fill=col, font=f)
    star = [(c + int(r * .25 * math.cos(a)), c - r // 2 + int(r * .25 * math.sin(a))) for a in
            [math.pi / 2 + i * 4 * math.pi / 5 for i in range(5)]]
    d.polygon(star, outline=col)
    layer = layer.rotate(rng.uniform(-30, 30), expand=True, resample=Image.BICUBIC)
    if hard:  # đè lên vùng nửa dưới (thường là số tiền/tổng)
        x, y = _ri(rng, 0, w - layer.width), _ri(rng, h // 3, h - layer.height)
    else:     # góc phải dưới
        x = _ri(rng, int(w * .55), w - layer.width)
        y = _ri(rng, int(h * .5), h - layer.height)
    out = img.convert("RGBA")
    out.alpha_composite(layer, (max(0, x), max(0, y)))
    return out.convert("RGB")


def signature(rng: random.Random, img: Image.Image) -> Image.Image:
    w, h = img.size
    d = ImageDraw.Draw(img)
    x0, y0 = rng.randint(int(w * .5), max(int(w * .5) + 1, w - 120)), rng.randint(int(h * .6), max(int(h * .6) + 1, h - 30))
    pts = [(x0 + i * 6, y0 + int(12 * math.sin(i * rng.uniform(.5, 1.2)) + rng.randint(-4, 4))) for i in range(rng.randint(10, 18))]
    d.line(pts, fill=(rng.randint(10, 40), rng.randint(40, 80), rng.randint(140, 200)), width=2, joint="curve")
    return img


def _pad(rng, img: Image.Image, frac: float) -> Image.Image:
    w, h = img.size
    p = int(max(w, h) * frac)
    bg = Image.new("RGB", (w + 2 * p, h + 2 * p), rng.choice(DESK))
    bg.paste(img, (p, p))
    return bg


def perspective(rng: random.Random, img: Image.Image, mag: float) -> Image.Image:
    if cv2 is None:
        return img
    a = np.array(img)
    h, w = a.shape[:2]
    j = lambda s: rng.uniform(0, mag) * s  # noqa: E731
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[j(w), j(h)], [w - j(w), j(h)], [w - j(w), h - j(h)], [j(w), h - j(h)]])
    M = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(a, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(out)


def gaussian_noise(rng: random.Random, img: Image.Image, sigma: float) -> Image.Image:
    a = np.asarray(img).astype(np.float32)
    nrng = np.random.default_rng(rng.randint(0, 2 ** 31))
    a += nrng.normal(0, sigma, a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def lighting(rng: random.Random, img: Image.Image, strength: float) -> Image.Image:
    a = np.asarray(img).astype(np.float32)
    h, w = a.shape[:2]
    gx = np.linspace(rng.uniform(1 - strength, 1), rng.uniform(1 - strength, 1), w)[None, :, None]
    gy = np.linspace(rng.uniform(1 - strength, 1), rng.uniform(1 - strength, 1), h)[:, None, None]
    a = a * gx * gy * rng.uniform(0.92, 1.05)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def jpeg(rng: random.Random, img: Image.Image, q: tuple[int, int]) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=rng.randint(*q))
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def fit_long_edge(img: Image.Image, lo: int = 640, hi: int = 1500) -> Image.Image:
    w, h = img.size
    m = max(w, h)
    if m > hi:
        s = hi / m
    elif m < lo and min(w, h) * (lo / m) >= 64:
        s = lo / m
    else:
        return img
    return img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)


# ------------------------------------------------------------------ ảnh chụp điện thoại (synth_v2)
def shadow(rng: random.Random, img: Image.Image) -> Image.Image:
    """Bóng đổ mềm (tay/điện thoại che sáng) trên một phần trang."""
    a = np.asarray(img).astype(np.float32)
    h, w = a.shape[:2]
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).polygon([(rng.randint(0, w), 0), (w, 0), (w, h), (rng.randint(0, w), h)], fill=255)
    m = np.asarray(mask.filter(ImageFilter.GaussianBlur(max(w, h) * 0.06))).astype(np.float32)[..., None] / 255
    a = a * (1 - m * rng.uniform(0.25, 0.45))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def motion_blur(rng: random.Random, img: Image.Image) -> Image.Image:
    if cv2 is None:
        return img.filter(ImageFilter.GaussianBlur(1.2))
    k = rng.choice([3, 5, 7])
    ker = np.zeros((k, k), np.float32)
    ker[k // 2, :] = 1.0 / k
    M = cv2.getRotationMatrix2D((k / 2 - .5, k / 2 - .5), rng.uniform(0, 180), 1)
    ker = cv2.warpAffine(ker, M, (k, k))
    ker /= max(float(ker.sum()), 1e-6)
    return Image.fromarray(cv2.filter2D(np.asarray(img), -1, ker))


def photo(rng: random.Random, img: Image.Image) -> Image.Image:
    """Ảnh chụp điện thoại: đặt trên bàn, phối cảnh mạnh, nghiêng, bóng đổ, mờ chuyển động, JPEG thấp."""
    img = img.convert("RGB")
    if rng.random() < 0.5:
        img = stamp(rng, img, hard=False)
    img = _pad(rng, img, rng.uniform(0.06, 0.14))
    img = perspective(rng, img, rng.uniform(0.08, 0.13))
    img = img.rotate(rng.uniform(-8, 8), resample=Image.BICUBIC, fillcolor=rng.choice(DESK))
    img = lighting(rng, img, 0.35)
    img = shadow(rng, img)
    img = motion_blur(rng, img) if rng.random() < 0.6 else img.filter(ImageFilter.GaussianBlur(rng.uniform(0.8, 1.4)))
    img = gaussian_noise(rng, img, rng.uniform(6, 12))
    img = jpeg(rng, img, (50, 75))
    return fit_long_edge(img, 1100, 1500)


DESK_BTC = [(96, 110, 124), (110, 125, 140), (84, 98, 112), (125, 138, 150), (70, 82, 96), (140, 150, 160)]


def btc_photo(rng: random.Random, img: Image.Image) -> Image.Image:
    """Như ảnh đề BTC: tờ giấy đặt trên bàn xanh xám, nghiêng nhẹ, phối cảnh nhẹ, có thể có dấu mộc, chất lượng khá."""
    img = img.convert("RGB")
    if rng.random() < 0.5:
        img = stamp(rng, img, hard=False)
    w, h = img.size
    p = int(max(w, h) * rng.uniform(0.04, 0.10))
    bg = Image.new("RGB", (w + 2 * p, h + 2 * p), rng.choice(DESK_BTC))
    bg.paste(img, (p + _ri(rng, -p // 3, p // 3), p + _ri(rng, -p // 3, p // 3)))
    img = bg
    if rng.random() < 0.6:
        img = perspective(rng, img, rng.uniform(0.02, 0.06))
    img = img.rotate(rng.uniform(-4, 4), resample=Image.BICUBIC, fillcolor=rng.choice(DESK_BTC))
    img = lighting(rng, img, rng.uniform(0.1, 0.25))
    if rng.random() < 0.4:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.8)))
    img = gaussian_noise(rng, img, rng.uniform(2, 6))
    img = jpeg(rng, img, (70, 90))
    return fit_long_edge(img, 1100, 1600)


def downscale(rng: random.Random, img: Image.Image, lo: int = 520, hi: int = 720, min_short: int = 260) -> Image.Image:
    """Ảnh độ phân giải thấp (chụp xa / nén). Không co nếu cạnh ngắn sẽ < min_short (hóa đơn in nhiệt hẹp)."""
    w, h = img.size
    s = rng.randint(lo, hi) / max(w, h)
    if s >= 1 or min(w, h) * s < min_short:
        return img
    img = img.resize((round(w * s), round(h * s)), Image.BILINEAR)
    return jpeg(rng, img, (75, 90))


def degrade(rng: random.Random, img: Image.Image, difficulty: str, photo_p: float = 0.0) -> Image.Image:
    """photo_p: xác suất ảnh `hard` đi theo nhánh ảnh chụp điện thoại (synth_v2), 0 = như synth_v1."""
    img = img.convert("RGB")
    if difficulty == "hard" and photo_p and rng.random() < photo_p:
        return photo(rng, img)
    if difficulty == "easy":
        if rng.random() < 0.3:
            img = signature(rng, img)
        if rng.random() < 0.4:
            img = _pad(rng, img, 0.03).rotate(rng.uniform(-1.2, 1.2), expand=False, resample=Image.BICUBIC, fillcolor=(200, 200, 200))
        img = jpeg(rng, img, (85, 95))
    elif difficulty == "medium":
        if rng.random() < 0.5:
            img = stamp(rng, img, hard=False)
        if rng.random() < 0.4:
            img = signature(rng, img)
        img = _pad(rng, img, rng.uniform(0.01, 0.05))
        img = img.rotate(rng.uniform(-2.5, 2.5), resample=Image.BICUBIC, fillcolor=rng.choice(DESK))
        img = lighting(rng, img, 0.12)
        img = gaussian_noise(rng, img, rng.uniform(2, 7))
        if rng.random() < 0.4:
            img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.8)))
        img = jpeg(rng, img, (70, 90))
    else:  # hard
        if rng.random() < 0.8:
            img = stamp(rng, img, hard=True)
        if rng.random() < 0.5:
            img = signature(rng, img)
        img = _pad(rng, img, rng.uniform(0.03, 0.07))
        img = perspective(rng, img, 0.05)
        img = img.rotate(rng.uniform(-4.5, 4.5), resample=Image.BICUBIC, fillcolor=rng.choice(DESK))
        img = lighting(rng, img, 0.25)
        img = gaussian_noise(rng, img, rng.uniform(5, 12))
        if rng.random() < 0.6:
            img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 1.1)))
        img = jpeg(rng, img, (60, 85))
    return fit_long_edge(img)


def make_negative(rng: random.Random, rendered: Image.Image | None) -> Image.Image:
    """Ảnh không đọc được chữ nào → nhãn P2 = {} (Luật 4)."""
    kind = rng.choice(["blank", "blur", "noise", "overexposed"] if rendered is not None else ["blank", "noise"])
    if kind == "overexposed":  # lóa toàn trang: chữ cháy trắng, không đọc được gì
        a = np.asarray(rendered.convert("RGB")).astype(np.float32)
        k = rng.uniform(0.004, 0.012)  # gần như trắng hoàn toàn: không được còn bóng chữ
        a = a * k + 255 * (1 - k)
        img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(rng.uniform(4, 7)))
        img = lighting(rng, gaussian_noise(rng, img, rng.uniform(2, 6)), 0.1)
        return fit_long_edge(jpeg(rng, img, (70, 90)))
    if kind == "blank" or rendered is None:
        w, h = rng.choice([(800, 1100), (600, 800), (1000, 700), (420, 900)])
        tone = rng.randint(215, 252)
        img = Image.new("RGB", (w, h), (tone, tone, max(0, tone - rng.randint(0, 12))))
        img = lighting(rng, img, 0.2)
        img = gaussian_noise(rng, img, rng.uniform(2, 8))
    elif kind == "blur":
        img = rendered.convert("RGB").filter(ImageFilter.GaussianBlur(rng.uniform(14, 24)))
        img = gaussian_noise(rng, img, rng.uniform(4, 10))
    else:
        w, h = rng.choice([(800, 1000), (700, 700)])
        nrng = np.random.default_rng(rng.randint(0, 2 ** 31))
        img = Image.fromarray(nrng.integers(90, 200, (h // 8, w // 8, 3), dtype=np.uint8)).resize((w, h), Image.BILINEAR)
        img = img.filter(ImageFilter.GaussianBlur(6))
    return fit_long_edge(jpeg(rng, img, (70, 90)))
