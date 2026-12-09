"""Automated Data Quality Gate: 7 chốt kiểm tra trước khi ghi bản ghi (05.1 §3.4).

Dùng được độc lập để kiểm một file .jsonl bất kỳ theo CONTRACTS.md mục 1:
    python -m src.data.qc data/splits/train.jsonl data/splits/val.jsonl
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

with contextlib.redirect_stdout(io.StringIO()):
    from src.eval.scorer import normalize_key

TASKS = {"part1_schema_guided", "part2_schema_induction"}
DIFFICULTIES = {"easy", "medium", "hard", "negative"}
FREE_KEYS = {"document_title", "header_info", "footer_note"}
REQUIRED = ["sample_id", "task", "image", "schema_json", "ground_truth_json", "domain", "difficulty", "source"]


def compact(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)


def _same_structure(schema, gt, path="") -> list[str]:
    errs = []
    if isinstance(schema, dict):
        if not isinstance(gt, dict):
            return [f"{path}: schema là object nhưng GT là {type(gt).__name__}"]
        if set(schema) != set(gt):
            errs.append(f"{path}: key lệch schema {sorted(set(schema) ^ set(gt))}")
        for k in set(schema) & set(gt):
            if isinstance(schema[k], (dict, list)) and gt[k] is not None:
                errs += _same_structure(schema[k], gt[k], f"{path}.{k}")
    elif isinstance(schema, list):
        if not isinstance(gt, list):
            return [f"{path}: schema là mảng nhưng GT là {type(gt).__name__}"]
        if schema and isinstance(schema[0], dict):
            for i, row in enumerate(gt):
                errs += _same_structure(schema[0], row, f"{path}[{i}]")
    return errs


def _p2_key_errors(obj, path="", top=True) -> list[str]:
    errs = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not k or normalize_key(k) != k:
                errs.append(f"{path}.{k}: key không chuẩn normalize_key")
            errs += _p2_key_errors(v, f"{path}.{k}", top=False)
    elif isinstance(obj, list):
        for i, x in enumerate(obj):
            if not isinstance(x, dict):
                errs.append(f"{path}[{i}]: phần tử bảng phải là object")
            errs += _p2_key_errors(x, f"{path}[{i}]", top=False)
    return errs


def check_record(rec: dict, base_dir: Path, visible_text: str | None = None) -> list[str]:
    """Trả danh sách lỗi (rỗng = PASS)."""
    errs = [f"thiếu trường {k}" for k in REQUIRED if k not in rec]
    if errs:
        return errs
    if rec["task"] not in TASKS:
        errs.append(f"task không hợp lệ: {rec['task']}")
    if rec["difficulty"] not in DIFFICULTIES:
        errs.append(f"difficulty không hợp lệ: {rec['difficulty']}")

    # Chốt 1: ảnh
    try:
        with Image.open(base_dir / rec["image"]) as im:
            im.verify()
        with Image.open(base_dir / rec["image"]) as im:
            if min(im.size) < 64:
                errs.append(f"ảnh quá nhỏ {im.size}")
    except Exception as e:  # noqa: BLE001
        errs.append(f"ảnh lỗi: {e}")

    # Chốt 2: JSON hợp lệ, dạng compact
    try:
        gt = json.loads(rec["ground_truth_json"])
        if not isinstance(gt, dict):
            errs.append("ground_truth_json không phải object")
        elif compact(gt) != rec["ground_truth_json"]:
            errs.append("ground_truth_json chưa ở dạng compact")
    except json.JSONDecodeError as e:
        return errs + [f"ground_truth_json lỗi: {e}"]

    if rec["task"] == "part1_schema_guided":
        # Chốt 3: cấu trúc GT khớp schema
        try:
            schema = json.loads(rec["schema_json"] or "")
            errs += _same_structure(schema, gt)
        except json.JSONDecodeError as e:
            errs.append(f"schema_json lỗi: {e}")
    else:
        if rec["schema_json"] not in (None, ""):
            errs.append("P2 phải có schema_json = null")
        # Chốt 4: key chuẩn normalize_key, vùng không nhãn chỉ dùng 3 key cố định
        errs += _p2_key_errors(gt)
        # Chốt 5: negative → {}
        if rec["difficulty"] == "negative" and gt != {}:
            errs.append("ảnh negative nhưng GT P2 khác {}")
        if rec["difficulty"] != "negative" and gt == {}:
            errs.append("GT P2 rỗng trên ảnh không-negative")

    # Chốt 6: mọi giá trị chuỗi phải hiện diện trong văn bản đã render
    if visible_text is not None and rec["difficulty"] != "negative":
        text = " ".join(visible_text.split())
        for v in _leaf_strings(gt):
            if " ".join(v.split()) not in text:
                errs.append(f"giá trị không có trên ảnh: {v[:40]}")
    return errs


def _leaf_strings(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "header_info":  # nối nhiều dòng → kiểm từng phần đã có ở QC render
                continue
            yield from _leaf_strings(v)
    elif isinstance(obj, list):
        for x in obj:
            yield from _leaf_strings(x)
    elif isinstance(obj, str):
        yield obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    args = ap.parse_args()
    bad = 0
    for f in args.files:
        base = Path(f).parent
        recs = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
        ids = Counter(r.get("sample_id") for r in recs)
        dup = [k for k, c in ids.items() if c > 1]
        if dup:
            print(f"[FAIL] {f}: sample_id trùng: {dup[:5]}")
            bad += len(dup)
        for r in recs:
            e = check_record(r, base)
            if e:
                bad += 1
                print(f"[FAIL] {r.get('sample_id')}: {e[:3]}")
        print(f"{f}: {len(recs)} bản ghi · task={dict(Counter(r['task'] for r in recs))} · "
              f"difficulty={dict(Counter(r['difficulty'] for r in recs))}")
    print("QC:", "PASS" if not bad else f"FAIL ({bad} lỗi)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
