"""Che cục bộ một vài GIÁ TRỊ trên ảnh (lóa đèn / mờ nhòe / vết mực) → nhãn của đúng các trường đó = null.

Đây là "negative cục bộ" (gợi ý BTC: ảnh lóa, ảnh mờ, ô trống). Khác ảnh negative toàn phần
({} ở P2), ở đây nhãn vẫn còn nhìn thấy nên key vẫn có, chỉ giá trị không đọc được → null
(Luật 6 Hybrid Rulebook + quy tắc P1 "bị che → null"). Dạy model KHÔNG bịa giá trị (lỗi E2).

Quy trình (build.py / probes.py):
    text, boxes = renderer.render_boxes(html, png, scale)
    targets = pick_targets(doc, text, boxes, rng)       # chọn 1–3 trường an toàn để che
    img = occlude(rng, img, [b for _, b in targets], kind)
    for f, _ in targets: f.value = None                  # rồi mới compile nhãn
Chỉ che trường đơn (Field, kể cả trong Group), không che ô bảng: cột bảng P1 có thể mang kiểu
"string" (không nhận null).
"""
from __future__ import annotations

import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .doc_ast import Doc, Field

KINDS = ("glare", "blur", "ink")


def _norm(s: str) -> str:
    return " ".join(s.split())


def pick_targets(doc: Doc, visible_text: str, boxes: list[dict], rng: random.Random,
                 k: tuple[int, int] = (1, 3)) -> list[tuple[Field, dict]]:
    """Chọn trường để che. Chỉ nhận giá trị xuất hiện ĐÚNG 1 lần trên trang (nếu nó còn hiện ở chỗ khác,
    model đọc được ở đó → nhãn null sẽ sai) và có đúng 1 hộp bao khớp."""
    text = _norm(visible_text)
    cands = []
    for f in doc.all_fields():
        if f.value is None or len(_norm(f.value)) < 2:
            continue
        v = _norm(f.value)
        if text.count(v) != 1:
            continue
        bs = [b for b in boxes if _norm(b["text"]) == v]
        if len(bs) != 1 or bs[0]["x1"] - bs[0]["x0"] < 4 or bs[0]["y1"] - bs[0]["y0"] < 4:
            continue
        cands.append((f, bs[0]))
    rng.shuffle(cands)
    # giữ lại ≥ 2 trường đọc được để tài liệu không thành negative toàn phần
    n_valued = sum(f.value is not None for f in doc.all_fields())
    n = min(rng.randint(*k), len(cands), max(0, n_valued - 2))
    return cands[:n]


def apply_targets(doc: Doc, targets: list[tuple[Field, dict]]) -> Doc:
    for f, _ in targets:
        f.value = None
    if targets and doc.total_valid is not None:
        # che mất số tiền → không còn kiểm được phép cộng → bỏ câu hỏi is_total_valid
        if any("total" in str(f.sem) or "amount" in str(f.sem) for f, _ in targets):
            doc.total_valid = None
    return doc


def _box(b: dict, img: Image.Image, pad: float) -> tuple[int, int, int, int]:
    h = b["y1"] - b["y0"]
    p = pad * h
    return (max(0, int(b["x0"] - p)), max(0, int(b["y0"] - p)),
            min(img.width, int(b["x1"] + p)), min(img.height, int(b["y1"] + p)))


def glare(rng: random.Random, img: Image.Image, b: dict) -> Image.Image:
    """Vệt lóa đèn: lõi trắng tuyệt đối phủ kín hộp giá trị, viền sáng tắt nhanh trong khoảng ~1 dòng chữ
    (để KHÔNG làm cháy luôn nhãn bên cạnh: nhãn phải còn đọc được vì key P2 vẫn tồn tại)."""
    w, h = img.size
    lh = max(4.0, b["y1"] - b["y0"])
    x0, y0 = max(0, b["x0"] - 0.08 * lh), max(0, b["y0"] - 0.2 * lh)
    x1, y1 = min(w, b["x1"] + 0.08 * lh), min(h, b["y1"] + 0.2 * lh)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = np.maximum(np.maximum(x0 - xx, xx - x1), 0)
    dy = np.maximum(np.maximum(y0 - yy, yy - y1), 0)
    # tắt nhanh theo chiều ngang (nhãn thường nằm ngay bên trái), loang hơn theo chiều dọc
    dist = np.sqrt((dx / (0.3 * lh)) ** 2 + (dy / (lh * rng.uniform(0.5, 0.9))) ** 2)
    alpha = np.exp(-dist ** 2)[..., None]  # = 1 trong hộp
    tint = np.array([255, 255, rng.randint(238, 255)], np.float32)
    a = np.asarray(img.convert("RGB")).astype(np.float32)
    a = a * (1 - alpha) + tint * alpha
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def blur(rng: random.Random, img: Image.Image, b: dict) -> Image.Image:
    """Nhòe cục bộ (nước, mờ nét): làm mờ mạnh + nhiễu đúng vùng giá trị, viền mềm."""
    x0, y0, x1, y1 = _box(b, img, 0.4)
    region = img.crop((x0, y0, x1, y1))
    r = max(6.0, (y1 - y0) * rng.uniform(0.45, 0.7))
    region = region.filter(ImageFilter.GaussianBlur(r)).filter(ImageFilter.GaussianBlur(r / 2))
    mask = Image.new("L", region.size, 0)
    m = max(2, int(min(region.size) * 0.12))
    ImageDraw.Draw(mask).rectangle([m, m, region.width - m, region.height - m], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(m))
    # lõi luôn che hết hộp giá trị gốc (mask đầy trong hộp không đệm)
    core = Image.new("L", region.size, 0)
    ImageDraw.Draw(core).rectangle([int(b["x0"]) - x0, int(b["y0"]) - y0, int(b["x1"]) - x0, int(b["y1"]) - y0], fill=255)
    mask = Image.fromarray(np.maximum(np.asarray(mask), np.asarray(core)))
    out = img.copy()
    out.paste(region, (x0, y0), mask)
    return out


def ink(rng: random.Random, img: Image.Image, b: dict) -> Image.Image:
    """Vết mực/bút xóa đè: dải màu đặc phủ giá trị (giống bị gạch xóa / dính mực)."""
    x0, y0, x1, y1 = _box(b, img, 0.15)
    out = img.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    col = rng.choice([(20, 30, 90), (15, 15, 15), (245, 245, 240), (120, 20, 20)])
    pts = []
    for i in range(9):
        t = i / 8
        pts.append((x0 + t * (x1 - x0), y0 + rng.uniform(-0.1, 0.1) * (y1 - y0)))
    for i in range(9):
        t = 1 - i / 8
        pts.append((x0 + t * (x1 - x0), y1 + rng.uniform(-0.1, 0.1) * (y1 - y0)))
    d.polygon(pts, fill=col)
    return out.filter(ImageFilter.GaussianBlur(0.6))


def occlude(rng: random.Random, img: Image.Image, boxes: list[dict], kind: str | None = None) -> Image.Image:
    for b in boxes:
        k = kind or rng.choice(KINDS)
        img = {"glare": glare, "blur": blur, "ink": ink}[k](rng, img, b)
    return img
