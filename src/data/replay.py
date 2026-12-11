"""Lấy mẫu "ôn bài" từ một bộ dữ liệu cũ (giữ nguyên cặp P1/P2 của cùng ảnh) để train tiếp không quên (D-018).

    python -m src.data.replay --src data/synth_v3 --n-images 1000 --out data/synth_v3/replay1000.jsonl
File ra nằm CẠNH records.jsonl gốc nên đường dẫn ảnh tương đối vẫn đúng khi đưa vào split.py.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--n-images", type=int, default=1000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    src = Path(args.src)
    out = Path(args.out)
    assert out.parent.resolve() == src.resolve(), "file ra phải nằm trong thư mục --src (giữ đường dẫn ảnh tương đối)"
    by_img = defaultdict(list)
    for l in open(src / "records.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r.get("split", "train") == "train":
            by_img[r["image"]].append(r)
    imgs = sorted(by_img)
    random.Random(args.seed).shuffle(imgs)
    pick = imgs[: args.n_images]
    n = 0
    with open(out, "w", encoding="utf-8") as f:
        for im in sorted(pick):
            for r in by_img[im]:
                r = dict(r)
                r["group_id"] = "replay|" + str(r.get("group_id"))
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                n += 1
    print(f"{out}: {len(pick)} ảnh · {n} bản ghi (từ {len(imgs)} ảnh train của {src})")


if __name__ == "__main__":
    main()
