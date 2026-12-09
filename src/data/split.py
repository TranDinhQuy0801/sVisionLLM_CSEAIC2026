"""Gộp nhiều nguồn records → data/splits/{train,val}.jsonl theo group split (chống rò rỉ).

    python -m src.data.split --sources data/synth_v1 [data/synth_v2 ...] --out data/splits

- Bản ghi đi theo trường `split` mà build.py đã gán theo bố cục (biến thể 4 → val). P1 và P2 của
  cùng một ảnh luôn cùng tập.
- Đường dẫn ảnh được viết lại tương đối so với thư mục out (CONTRACTS.md mục 1).
- Golden samples (data/golden) KHÔNG BAO GIỜ vào train; thêm vào val bằng --golden.
- In ra checksum MD5 của val.jsonl: val đã chốt thì không đổi (CONTRACTS.md mục 2).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path


def load(src: Path) -> list[dict]:
    f = src / "records.jsonl" if src.is_dir() else src
    recs = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
    for r in recs:
        r["_abs_image"] = (f.parent / r["image"]).resolve()
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--golden", default=None, help="data/golden/golden.jsonl → thêm vào val")
    ap.add_argument("--out", default="data/splits")
    ap.add_argument("--overwrite", action="store_true", help="cho phép ghi đè val.jsonl đã có (val đã chốt md5!)")
    args = ap.parse_args()
    out = Path(args.out)
    if (out / "val.jsonl").exists() and not args.overwrite:
        raise SystemExit(f"[dừng] {out}/val.jsonl đã tồn tại và có thể là val ĐÃ CHỐT (CONTRACTS mục 2). "
                         f"Dùng --out khác (vd data/splits_v2) hoặc --overwrite nếu chắc chắn.")
    out.mkdir(parents=True, exist_ok=True)

    buckets: dict[str, list[dict]] = {"train": [], "val": []}
    for s in args.sources:
        for r in load(Path(s)):
            buckets[r.get("split", "train")].append(r)
    if args.golden:
        for r in load(Path(args.golden)):
            r["split"] = "val"
            buckets["val"].append(r)

    # Chống rò rỉ: một group_id chỉ được ở một tập
    g_train = {r.get("group_id") for r in buckets["train"]}
    leak = [r["sample_id"] for r in buckets["val"] if r.get("group_id") and r.get("group_id") in g_train]
    assert not leak, f"rò rỉ group giữa train/val: {leak[:5]}"

    for name, recs in buckets.items():
        path = out / f"{name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for r in sorted(recs, key=lambda x: x["sample_id"]):
                r = dict(r)
                r["image"] = os.path.relpath(r.pop("_abs_image"), out.resolve())
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        md5 = hashlib.md5(path.read_bytes()).hexdigest()
        print(f"{path}: {len(recs)} bản ghi · md5={md5} · task={dict(Counter(r['task'] for r in recs))} · "
              f"domain={len({r['domain'] for r in recs})} chủ đề")


if __name__ == "__main__":
    main()
