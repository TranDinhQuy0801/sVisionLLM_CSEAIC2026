"""Dựng hội thoại từ một bản ghi (CONTRACTS.md mục 3). DÙNG CHUNG cho train và infer để đảm bảo
train–serve parity: cùng system prompt, cùng user prompt, cùng cách xử lý ảnh.

    from src.prompting import load_prompts, build_messages, load_image
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from PIL import Image, ImageOps

# Ngân sách pixel mặc định cho Qwen3-VL (lưới 32 px/token): 256..1024 visual tokens (05.2 §3.1)
MIN_PIXELS = 256 * 32 * 32
MAX_PIXELS = 1024 * 32 * 32


def load_prompts(prompts_dir: str | Path = "prompts") -> dict:
    d = Path(prompts_dir)
    p = {
        "system": (d / "system.txt").read_text(encoding="utf-8").strip(),
        "user_part1": (d / "user_part1.txt").read_text(encoding="utf-8").strip(),
        "user_part2": (d / "user_part2.txt").read_text(encoding="utf-8").strip(),
    }
    assert "{schema}" in p["user_part1"], "user_part1.txt bắt buộc chứa {schema}"
    # Tùy chọn: biến thể user prompt để augment khi train (Run 2a). Không ảnh hưởng infer.
    var = d / "user_variants.json"
    p["variants"] = json.loads(var.read_text(encoding="utf-8")) if var.exists() else {}
    return p


def load_image(path: str | Path, min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS) -> Image.Image:
    """RGB + xoay theo EXIF + giữ tổng pixel trong [min_pixels, max_pixels] (giữ tỉ lệ khung)."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = img.size
    px = w * h
    if px > max_pixels:
        s = (max_pixels / px) ** 0.5
    elif px < min_pixels:
        s = (min_pixels / px) ** 0.5
    else:
        return img
    return img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BICUBIC)


def user_text(rec: dict, prompts: dict, rng: random.Random | None = None, aug_p: float = 0.0) -> str:
    part1 = rec["task"] == "part1_schema_guided"
    key = "user_part1" if part1 else "user_part2"
    tpl = prompts[key]
    if rng is not None and aug_p > 0 and prompts.get("variants", {}).get(key) and rng.random() < aug_p:
        tpl = rng.choice(prompts["variants"][key])
    if part1:
        schema = json.dumps(json.loads(rec["schema_json"]), ensure_ascii=False)
        return tpl.replace("{schema}", schema)
    return tpl


def build_messages(rec: dict, image, prompts: dict, with_answer: bool = False,
                   rng: random.Random | None = None, aug_p: float = 0.0) -> list[dict]:
    """[system, user(ảnh + text)] (+ assistant = ground_truth_json compact khi train)."""
    msgs = [
        {"role": "system", "content": [{"type": "text", "text": prompts["system"]}]},
        {"role": "user", "content": [{"type": "image", "image": image},
                                     {"type": "text", "text": user_text(rec, prompts, rng, aug_p)}]},
    ]
    if with_answer:
        answer = json.dumps(json.loads(rec["ground_truth_json"]), ensure_ascii=False)
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return msgs


def load_records(path: str | Path) -> list[dict]:
    """Đọc .jsonl và gắn đường dẫn ảnh tuyệt đối vào `_image_path`."""
    path = Path(path)
    recs = []
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            r["_image_path"] = str((path.parent / r["image"]).resolve())
            recs.append(r)
    return recs
