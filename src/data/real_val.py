"""Đóng gói bộ REAL_VAL (ảnh giấy tờ THẬT, nhãn gán TAY) thành records.jsonl chuẩn CONTRACTS mục 1.

Gán nhãn: mỗi ảnh một file nhãn cùng tên trong data/real_val/labels/, ví dụ
    data/real_val/images/rv_001.jpg
    data/real_val/labels/rv_001.json
        {
          "domain": "hoa_don_ban_le",          # tên chủ đề, tự đặt, snake_case
          "difficulty": "medium",              # easy | medium | hard | negative
          "note": "chụp điện thoại, hơi nghiêng",   # tùy chọn
          "p2": { ...nhãn Phần 2 theo Hybrid Rulebook... },
          "p1_schema": { ...schema Phần 1... },
          "p1": { ...đáp án Phần 1, cùng cấu trúc p1_schema... }
        }
Ảnh negative: "p2": {} và p1 để mọi trường null (bảng = []).

    python -m src.data.real_val key "SĐT liên hệ:"           # → sdt_lien_he (đúng normalize_key của BTC)
    python -m src.data.real_val build --dir data/real_val      # kiểm từng file nhãn → records.jsonl
    python -m src.data.qc data/real_val/records.jsonl          # QC chung (chốt 1–5, 7)

KHÔNG dùng ChatGPT/Claude/Gemini để gán nhãn (thể lệ cấm). Script chỉ kiểm định dạng, không đoán nội dung.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

with contextlib.redirect_stdout(io.StringIO()):
    from src.eval.scorer import normalize_key

from .qc import _p2_key_errors, _same_structure, compact

FREE_KEYS = {"document_title", "header_info", "footer_note"}
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")


def check_label(lab: dict, name: str) -> list[str]:
    errs = []
    for k in ("domain", "difficulty", "p2", "p1_schema", "p1"):
        if k not in lab:
            errs.append(f"thiếu '{k}'")
    if errs:
        return errs
    if lab["difficulty"] not in ("easy", "medium", "hard", "negative"):
        errs.append(f"difficulty sai: {lab['difficulty']}")
    if normalize_key(lab["domain"]) != lab["domain"]:
        errs.append(f"domain nên là snake_case: {normalize_key(lab['domain'])}")
    p2 = lab["p2"]
    if not isinstance(p2, dict):
        errs.append("p2 phải là object")
    else:
        errs += [f"p2{e}" for e in _p2_key_errors(p2)]
        if lab["difficulty"] == "negative" and p2 != {}:
            errs.append("ảnh negative thì p2 phải là {}")
        if lab["difficulty"] != "negative" and not p2:
            errs.append("p2 rỗng trên ảnh không-negative")
        for k, v in p2.items():
            if k in FREE_KEYS and not (isinstance(v, str) and v.strip()):
                errs.append(f"p2.{k} phải là chuỗi khác rỗng (không có vùng đó thì bỏ hẳn key)")
    if not isinstance(lab["p1_schema"], dict) or not isinstance(lab["p1"], dict):
        errs.append("p1_schema và p1 phải là object")
    else:
        errs += [f"p1{e}" for e in _same_structure(lab["p1_schema"], lab["p1"])]
        if "is_total_valid" in lab["p1"] and not isinstance(lab["p1"]["is_total_valid"], (bool, type(None))):
            errs.append("p1.is_total_valid phải là true/false/null")
    return [f"{name}: {e}" for e in errs]


def build(d: Path) -> int:
    imgs = {p.stem: p for p in sorted((d / "images").iterdir()) if p.suffix.lower() in IMG_EXT}
    labs = {p.stem: p for p in sorted((d / "labels").glob("*.json"))}
    errs = [f"{s}: có ảnh nhưng chưa có nhãn" for s in imgs.keys() - labs.keys()]
    errs += [f"{s}: có nhãn nhưng không thấy ảnh" for s in labs.keys() - imgs.keys()]
    recs = []
    for stem in sorted(imgs.keys() & labs.keys()):
        try:
            lab = json.loads(labs[stem].read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            errs.append(f"{stem}: file nhãn không phải JSON hợp lệ: {e}")
            continue
        e = check_label(lab, stem)
        if e:
            errs += e
            continue
        common = {"image": f"images/{imgs[stem].name}", "domain": lab["domain"], "difficulty": lab["difficulty"],
                  "source": "real_val", "split": "val", "group_id": f"real|{stem}"}
        recs.append(dict(sample_id=f"real_{stem}_p2", task="part2_schema_induction", schema_json=None,
                         ground_truth_json=compact(lab["p2"]), **common))
        recs.append(dict(sample_id=f"real_{stem}_p1", task="part1_schema_guided", schema_json=compact(lab["p1_schema"]),
                         ground_truth_json=compact(lab["p1"]), **common))
    for e in errs:
        print("[LỖI]", e)
    out = d / "records.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    doms = sorted({r["domain"] for r in recs})
    print(f"{out}: {len(recs) // 2} ảnh hợp lệ → {len(recs)} bản ghi · {len(doms)} chủ đề: {', '.join(doms)}")
    print("KẾT QUẢ:", "PASS" if not errs else f"FAIL ({len(errs)} lỗi; ảnh lỗi KHÔNG được ghi vào records.jsonl)")
    return 1 if errs else 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("key", help="in normalize_key của một hay nhiều nhãn")
    k.add_argument("labels", nargs="+")
    b = sub.add_parser("build", help="kiểm nhãn + ghi records.jsonl")
    b.add_argument("--dir", default="data/real_val")
    args = ap.parse_args()
    if args.cmd == "key":
        for lb in args.labels:
            print(f"{lb!r:40s} → {normalize_key(lb)}")
        return 0
    return build(Path(args.dir))


if __name__ == "__main__":
    sys.exit(main())
