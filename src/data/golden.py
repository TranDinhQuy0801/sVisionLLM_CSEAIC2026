"""Tải 6 Golden Samples của BTC từ Hugging Face → data/golden/golden.jsonl (CONTRACTS.md mục 1).

    python -m src.data.golden --out data/golden

Golden samples chỉ dùng để kiểm tra (smoke test / val), KHÔNG BAO GIỜ đưa vào train.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = "danny2507/HoiThiKyThuatAI2026_VLM_OCR_golden_samples"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/golden")
    args = ap.parse_args()
    from datasets import load_dataset

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    ds = load_dataset(REPO, split="train")
    with open(out / "golden.jsonl", "w", encoding="utf-8") as f:
        for r in ds:
            img_name = "_".join(r["sample_id"].split("_")[:2]) + ".png"  # golden_01_p1 → golden_01.png (dùng chung ảnh)
            if not (out / "images" / img_name).exists():
                r["image"].convert("RGB").save(out / "images" / img_name)
            schema = r.get("schema_json") or None
            gt = json.dumps(json.loads(r["ground_truth_json"]), ensure_ascii=False)
            rec = {
                "sample_id": r["sample_id"], "task": r["task"], "image": f"images/{img_name}",
                "schema_json": json.dumps(json.loads(schema), ensure_ascii=False) if schema else None,
                "ground_truth_json": gt, "domain": r.get("domain") or "unknown",
                "difficulty": r.get("difficulty") if r.get("difficulty") in ("easy", "medium", "hard", "negative") else "medium",
                "difficulty_raw": r.get("difficulty"), "source": "golden",
                "split": "val", "group_id": f"golden|{img_name}",
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(rec["sample_id"], rec["task"], rec["domain"], rec["difficulty"])
    print(f"→ {out / 'golden.jsonl'}")


if __name__ == "__main__":
    main()
