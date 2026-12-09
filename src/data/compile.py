"""Biên dịch Doc AST → nhãn Phần 1 (schema-guided) và Phần 2 (schema induction).

Phần 2 dùng ĐÚNG hàm `normalize_key` chính thức của BTC (import từ src/eval/scorer.py).
"""
from __future__ import annotations

import contextlib
import io
import random

from .doc_ast import Doc, Field, Group, Table

with contextlib.redirect_stdout(io.StringIO()):  # scorer.py in "normalize_key() OK!" khi import
    from src.eval.scorer import normalize_key

FREE_KEYS = ("document_title", "header_info", "footer_note")  # Luật 2
P1_TYPE = "string | null"
# Golden samples của BTC dùng lặp lại các trường gây nhiễu này ở mọi tài liệu → luôn có trong pool
COMMON_DISTRACTORS = ["bank_swift_code", "branch_code", "approver_name"]


class LabelError(ValueError):
    pass


def _put(d: dict, key: str, value, where: str):
    if not key:
        raise LabelError(f"key rỗng tại {where}")
    if key in d:
        raise LabelError(f"trùng key '{key}' tại {where}")
    d[key] = value


# ------------------------------------------------------------------ Phần 2
def compile_p2(doc: Doc) -> dict:
    out: dict = {}
    if doc.title:
        _put(out, "document_title", doc.title, "title")
    if doc.header_lines:
        _put(out, "header_info", " ".join(doc.header_lines), "header")
    for it in doc.items:
        if isinstance(it, Field):
            k = normalize_key(it.label)
            if k in FREE_KEYS:
                raise LabelError(f"nhãn '{it.label}' trùng key không nhãn")
            _put(out, k, it.value, it.label)
        elif isinstance(it, Group):
            inner: dict = {}
            for f in it.fields:
                _put(inner, normalize_key(f.label), f.value, f"{it.label}/{f.label}")
            _put(out, normalize_key(it.label), inner, it.label)
        elif isinstance(it, Table):
            keys = [normalize_key(c.label) for c in it.columns]
            if len(set(keys)) != len(keys) or not all(keys):
                raise LabelError(f"cột bảng trùng/rỗng: {keys}")
            rows = [dict(zip(keys, r)) for r in it.rows]
            _put(out, normalize_key(it.title), rows, it.title)
        else:
            raise TypeError(type(it))
    if doc.footer_note:
        _put(out, "footer_note", doc.footer_note, "footer")
    return out


# ------------------------------------------------------------------ Phần 1
def _pick(rng: random.Random, sem) -> str:
    return rng.choice(sem) if isinstance(sem, tuple) else sem


def compile_p1(doc: Doc, rng: random.Random, keep: tuple[float, float] = (0.6, 0.85),
               n_distract: tuple[int, int] = (1, 3), p_total: float = 0.7) -> tuple[dict, dict]:
    """Trả (schema, ground_truth). Schema là một tập con các trường có trên ảnh (đổi sang key
    tiếng Anh) + vài trường không có trên ảnh (đáp án null) + `is_total_valid` nếu có phép cộng."""
    p_keep = rng.uniform(*keep)
    schema: dict = {}
    gt: dict = {}

    def add(key, sch, val):
        if key in schema:  # đồng nghĩa va chạm → bỏ qua trường này
            return False
        schema[key], gt[key] = sch, val
        return True

    units = list(doc.items)
    for it in units:
        if isinstance(it, Field):
            if rng.random() < p_keep:
                add(_pick(rng, it.sem), P1_TYPE, it.value)
        elif isinstance(it, Group):
            if rng.random() < max(p_keep, 0.75):
                chosen = [f for f in it.fields if rng.random() < p_keep] or [rng.choice(it.fields)]
                sch, val = {}, {}
                for f in chosen:
                    k = _pick(rng, f.sem)
                    if k not in sch:
                        sch[k], val[k] = P1_TYPE, f.value
                add(_pick(rng, it.sem), sch, val)
        elif isinstance(it, Table):
            if rng.random() < 0.8:
                cols = [i for i in range(len(it.columns)) if rng.random() < max(p_keep, 0.7)]
                if len(cols) < 2:
                    cols = sorted(rng.sample(range(len(it.columns)), min(2, len(it.columns))))
                keys = []
                for i in cols:
                    k = _pick(rng, it.columns[i].sem)
                    keys.append(k if k not in keys else f"{k}_{i}")
                cell_type = rng.choice([P1_TYPE, "string"])  # golden_03 dùng "string" cho cột bảng
                sch = [{k: cell_type for k in keys}]
                val = [{k: r[i] for k, i in zip(keys, cols)} for r in it.rows]
                add(_pick(rng, it.sem), sch, val)

    if len(schema) < 2:  # đảm bảo schema không quá nghèo
        for f in doc.all_fields():
            if len(schema) >= 2:
                break
            if f.value is not None:
                add(_pick(rng, f.sem), P1_TYPE, f.value)

    # Trường gây nhiễu: có vẻ hợp lý nhưng không có trên ảnh → null (kỷ luật null)
    pool = list(dict.fromkeys(list(doc.distractors) + COMMON_DISTRACTORS))
    rng.shuffle(pool)
    for d in pool[: rng.randint(*n_distract)]:
        add(_pick(rng, d), P1_TYPE, None)

    if doc.total_valid is not None and rng.random() < p_total:
        add("is_total_valid", "boolean", bool(doc.total_valid))

    # Xáo thứ tự key (giữ cặp schema/gt khớp nhau) để model không học vẹt vị trí
    keys = list(schema.keys())
    rng.shuffle(keys)
    return {k: schema[k] for k in keys}, {k: gt[k] for k in keys}


def negative_p1(schema: dict) -> dict:
    """Ảnh negative: mọi trường null (giữ nguyên cấu trúc)."""
    def nullify(s):
        if isinstance(s, dict):
            return {k: nullify(v) for k, v in s.items()}
        if isinstance(s, list):
            return []
        return None
    return nullify(schema)
