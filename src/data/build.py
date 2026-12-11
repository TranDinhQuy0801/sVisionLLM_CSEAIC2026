"""Sinh bộ dữ liệu tổng hợp: Doc AST → HTML → ảnh → làm nhiễu → nhãn P1/P2 → QC → records.jsonl.

    # synth_v1 (giữ nguyên hành vi cũ khi không truyền cờ mới)
    python -m src.data.build --out data/synth_v1 --n-train 80 --n-val 6 --seed 2026
    # synth_v2 (D-013): negative cục bộ + ảnh chụp + độ phân giải thấp + chữ viết tay + negative P1
    python -m src.data.build --out data/synth_v2 --n-train 100 --n-val 6 --seed 2027 --preset v2

Đầu ra (CONTRACTS.md mục 1):
    <out>/images/<base_id>.jpg
    <out>/records.jsonl     (mỗi ảnh → 1 bản ghi P2 + 1 bản ghi P1)
    <out>/rejected.jsonl    (bản ghi bị QC loại, kèm lý do)
    <out>/build_meta.json   (tham số sinh + thống kê)
Trường phụ: `split`, `group_id`, `template_variant`, `aug` (danh sách biến đổi đã áp, để phân tích).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import tempfile
import time
from collections import Counter
from pathlib import Path

from PIL import Image

from .compile import LabelError, compile_p1, compile_p2, negative_p1
from .degrade import btc_photo, degrade, downscale, make_negative, photo
from . import domains as domains_mod
from .domains import DOMAINS, inject_empty_field
from .occlude import apply_targets, occlude, pick_targets
from .probes import empty_heavy, label_paraphrase, long_table
from .qc import check_record, compact
from .render import Renderer, btc_style, sample_style, to_html

TRAIN_VARIANTS = (1, 2, 3)
VAL_VARIANT = 4  # bố cục chỉ dùng cho val → đo tổng quát hóa sang mẫu lạ
HAND_FONTS = ["Pangolin", "Patrick Hand", "Itim", "Dancing Script", "Charm"]  # có bộ ký tự tiếng Việt
INKS = ["#1b2a8f", "#0d2a6b", "#1a1a1a", "#203a9a"]

# Giá trị mặc định ≈ synth_v1 (cùng phân phối, nhưng không tái tạo bit-exact synth_v1 cũ vì thứ tự rng đã đổi;
# val đã chốt bằng md5 nên không bị ảnh hưởng). --preset v2 bật các bổ sung theo gợi ý BTC (D-013).
PRESETS = {
    "v1": dict(neg=0.05, p_occlude=0.0, p_photo=0.0, p_lowres=0.0, p_hand=0.0, p1_negative=False,
               p_long=0.0, p_empty=0.0, p_label=0.0, p_faint=0.0, p_wrong_total=0.5, train_variants=TRAIN_VARIANTS),
    # v2 chỉnh theo probe v1 (D-016): bảng dài là lỗ hổng lớn nhất; che cục bộ v1 đã xử lý khá → giảm còn 10%
    "v2": dict(neg=0.07, p_occlude=0.10, p_photo=0.45, p_lowres=0.10, p_hand=0.12, p1_negative=True,
               p_long=0.12, p_empty=0.10, p_label=0.15, p_faint=0.0, p_wrong_total=0.5, train_variants=TRAIN_VARIANTS),
    # v3 (D-017): sửa chỗ v2 thua v1 — bố cục nhãn-trên-giá-trị (variant 4) vào train, nhãn nhỏ/nhạt ở mọi bố cục,
    # tổng sai 30% (model không cộng được → giữ tiên nghiệm "đa số đúng"), đổi nhãn giảm còn 8%, + 10 domain mới
    "v3": dict(neg=0.07, p_occlude=0.10, p_photo=0.40, p_lowres=0.10, p_hand=0.10, p1_negative=True,
               p_long=0.10, p_empty=0.10, p_label=0.08, p_faint=0.30, p_wrong_total=0.30, train_variants=(1, 2, 3, 4)),
    # v4 (D-018): 5 họ chủ đề kiểu đề BTC chung kết (--domains btc_*): bố cục BTC 85%, ảnh chụp nhẹ nền xanh xám 45%,
    # tổng sai 35% (mẫu BTC có tổng sai), bỏ đổi nhãn (nhãn đã đa dạng sẵn: viết tắt, ghép "/")
    "v4": dict(neg=0.05, p_occlude=0.06, p_photo=0.30, p_lowres=0.08, p_hand=0.04, p1_negative=True,
               p_long=0.08, p_empty=0.06, p_label=0.0, p_faint=0.15, p_wrong_total=0.35, train_variants=(1, 2, 3, 4),
               p_btc_style=0.85, p_btc_photo=0.45),
}


def diff_dist(neg: float):
    rest = 1 - neg
    return [("easy", 0.30 * rest / 0.95), ("medium", 0.40 * rest / 0.95), ("hard", 0.25 * rest / 0.95), ("negative", neg)]


def pick_difficulty(rng: random.Random, dist) -> str:
    x, acc = rng.random(), 0.0
    for name, p in dist:
        acc += p
        if x < acc:
            return name
    return dist[-1][0]


def seed_for(seed: int, *parts) -> int:
    h = hashlib.sha256(("|".join(map(str, (seed,) + parts))).encode()).hexdigest()
    return int(h[:12], 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-train", type=int, default=80, help="số ảnh train mỗi chủ đề")
    ap.add_argument("--n-val", type=int, default=6, help="số ảnh val mỗi chủ đề (bố cục riêng)")
    ap.add_argument("--domains", nargs="*", default=None, help="mặc định: tất cả")
    ap.add_argument("--domain-weights", default=None,
                    help='JSON {"domain": hệ số} nhân với --n-train, vd \'{"bien_nhan_dat_coc": 1.5}\'')
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--source", default=None, help="giá trị trường source (mặc định = tên thư mục out)")
    ap.add_argument("--preset", choices=list(PRESETS), default="v1")
    ap.add_argument("--neg", type=float, default=None, help="tỉ lệ ảnh negative toàn phần")
    ap.add_argument("--p-occlude", type=float, default=None, help="xác suất che cục bộ 1–3 giá trị (lóa/mờ/mực)")
    ap.add_argument("--p-photo", type=float, default=None, help="tỉ lệ ảnh hard đi nhánh ảnh chụp điện thoại")
    ap.add_argument("--p-lowres", type=float, default=None, help="xác suất co ảnh xuống 520–720 px")
    ap.add_argument("--p-hand", type=float, default=None, help="xác suất giá trị viết tay (font web, mực xanh)")
    ap.add_argument("--p-long", type=float, default=None, help="xác suất kéo bảng thành 12–30 dòng")
    ap.add_argument("--p-empty", type=float, default=None, help="xác suất bỏ trống ~45%% trường (kỷ luật null)")
    ap.add_argument("--p-label", type=float, default=None, help="xác suất đổi cách viết nhãn (dạy đọc nhãn, không học thuộc key)")
    ap.add_argument("--overwrite", action="store_true", help="cho phép ghi đè thư mục --out đã có records.jsonl")
    ap.add_argument("--p1-negative", type=int, choices=[0, 1], default=None, help="ảnh negative sinh thêm bản ghi P1 (mọi trường null)")
    args = ap.parse_args()
    cfg = dict(PRESETS[args.preset])
    for k in cfg:
        v = getattr(args, k, None)
        if v is not None:
            cfg[k] = bool(v) if k == "p1_negative" else v
    dist = diff_dist(cfg["neg"])
    domains_mod.P_WRONG_TOTAL = cfg["p_wrong_total"]
    weights = json.loads(args.domain_weights) if args.domain_weights else {}

    out = Path(args.out)
    if (out / "records.jsonl").exists() and not args.overwrite:
        raise SystemExit(f"[dừng] {out} đã có records.jsonl (có thể đang được train/val dùng). "
                         f"Đổi --out (vd data/synth_v2) hoặc thêm --overwrite nếu chắc chắn.")
    (out / "images").mkdir(parents=True, exist_ok=True)
    source = args.source or out.name
    domains = args.domains or list(DOMAINS)
    unknown = set(domains) - set(DOMAINS)
    assert not unknown, f"chủ đề không tồn tại: {unknown}"
    tmp = Path(tempfile.mkdtemp())

    renderer = Renderer()
    seen_img, seen_label = set(), set()
    stats, augs = Counter(), Counter()
    t0 = time.time()
    with open(out / "records.jsonl", "w", encoding="utf-8") as fo, open(out / "rejected.jsonl", "w", encoding="utf-8") as fr:
        for dom in domains:
            make = DOMAINS[dom]
            n_train = round(args.n_train * float(weights.get(dom, 1.0)))
            for i in range(n_train + args.n_val):
                split = "train" if i < n_train else "val"
                rng = random.Random(seed_for(args.seed, dom, i))
                base_id = f"{source}_{dom}_{i:05d}"
                variant = VAL_VARIANT if split == "val" else rng.choice(cfg["train_variants"])
                difficulty = pick_difficulty(rng, dist)
                aug = []
                try:
                    doc = inject_empty_field(make(rng), rng)
                    if rng.random() < cfg["p_long"]:
                        try:
                            doc = long_table(doc, rng, make, dom, i, salt=f"train-long-{args.seed}", rows=(12, 30))
                            aug.append("long")
                        except LabelError:
                            pass  # chủ đề không có bảng
                    if rng.random() < cfg["p_label"]:
                        try:
                            doc = label_paraphrase(doc, rng)
                            aug.append("label")
                        except LabelError:
                            pass
                    if rng.random() < cfg["p_empty"]:
                        doc = empty_heavy(doc, rng)
                        aug.append("empty")
                    compile_p2(doc)  # bắt LabelError sớm, trước khi tốn công render
                except LabelError as e:
                    stats["label_error"] += 1
                    fr.write(json.dumps({"base_id": base_id, "reason": str(e)}, ensure_ascii=False) + "\n")
                    continue

                style = sample_style(rng, doc, variant)
                if cfg.get("p_btc_style") and rng.random() < cfg["p_btc_style"]:
                    style = btc_style(rng, doc)
                    aug.append("btcstyle")
                if rng.random() < cfg["p_faint"]:  # nhãn nhỏ / nhạt / xám như form in mờ, app ngân hàng, vé
                    style.update(lb_scale=rng.choice([0.72, 0.8, 0.88]), lb_op=rng.choice([0.5, 0.6, 0.7, 0.85]),
                                 lb_extra=rng.choice(["", "text-transform:none", "letter-spacing:.3px"]))
                    aug.append("faint")
                if difficulty != "negative" and rng.random() < cfg["p_hand"]:
                    style.update(webfont=rng.choice(HAND_FONTS), hand_values=True, ink=rng.choice(INKS))
                    aug.append("hand")
                raw_png = tmp / "r.png"
                scale = rng.choice([1.0, 1.25, 1.5])
                visible, boxes = renderer.render_boxes(to_html(doc, style), str(raw_png), scale=scale)
                if "hand" in aug and not renderer.webfont_ok(style["webfont"], scale):
                    stats["hand_font_fallback"] += 1
                with Image.open(raw_png) as im:
                    rendered = im.convert("RGB")

                if difficulty != "negative" and rng.random() < cfg["p_occlude"]:
                    targets = pick_targets(doc, visible, boxes, rng)
                    if targets:
                        rendered = occlude(rng, rendered, [b for _, b in targets])
                        apply_targets(doc, targets)
                        aug.append(f"occlude{len(targets)}")

                try:
                    p2 = compile_p2(doc)
                    schema, p1 = compile_p1(doc, random.Random(seed_for(args.seed, dom, i, "p1")))
                except LabelError as e:
                    stats["label_error"] += 1
                    fr.write(json.dumps({"base_id": base_id, "reason": str(e)}, ensure_ascii=False) + "\n")
                    continue

                if difficulty == "negative":
                    img = make_negative(rng, rendered)
                else:
                    if cfg.get("p_btc_photo") and difficulty in ("medium", "hard") and rng.random() < cfg["p_btc_photo"]:
                        img = btc_photo(rng, rendered)
                        aug.append("btcphoto")
                    elif difficulty == "hard" and rng.random() < cfg["p_photo"]:
                        img = photo(rng, rendered)
                        aug.append("photo")
                    else:
                        img = degrade(rng, rendered, difficulty)
                    if rng.random() < cfg["p_lowres"]:
                        small = downscale(rng, img)
                        if small.size != img.size:
                            img = small
                            aug.append("lowres")
                rel = f"images/{base_id}.jpg"
                img.save(out / rel, "JPEG", quality=92)

                h_img = hashlib.sha256((out / rel).read_bytes()).hexdigest()
                h_lab = hashlib.sha256(compact([dom, p2]).encode()).hexdigest()
                if h_img in seen_img or (difficulty != "negative" and h_lab in seen_label):  # Chốt 7: trùng lặp
                    stats["duplicate"] += 1
                    (out / rel).unlink()
                    continue
                seen_img.add(h_img)
                seen_label.add(h_lab)

                common = {"image": rel, "domain": dom, "difficulty": difficulty, "source": source,
                          "split": split, "group_id": f"{dom}|v{variant}|{base_id}", "template_variant": variant,
                          "aug": aug}
                recs = [dict(sample_id=f"{base_id}_p2", task="part2_schema_induction", schema_json=None,
                             ground_truth_json=compact({} if difficulty == "negative" else p2), **common)]
                if difficulty != "negative" or cfg["p1_negative"]:
                    gt1 = negative_p1(schema) if difficulty == "negative" else p1
                    recs.append(dict(sample_id=f"{base_id}_p1", task="part1_schema_guided", schema_json=compact(schema),
                                     ground_truth_json=compact(gt1), **common))
                for r in recs:
                    errs = check_record(r, out, visible_text=visible)
                    if errs:
                        stats["qc_reject"] += 1
                        fr.write(json.dumps({"sample_id": r["sample_id"], "reason": errs}, ensure_ascii=False) + "\n")
                        continue
                    fo.write(json.dumps(r, ensure_ascii=False) + "\n")
                    stats[f"{split}_{r['task'][:5]}"] += 1
                    stats[f"diff_{difficulty}"] += 1
                    for a in aug:
                        augs[a.rstrip("0123456789")] += 1
            print(f"[{dom}] xong · {dict(stats)} · {time.time() - t0:.0f}s", flush=True)
    renderer.close()
    if stats["hand_font_fallback"]:
        print(f"[CẢNH BÁO] {stats['hand_font_fallback']} ảnh không tải được font viết tay (máy offline?)")
    meta = {"args": vars(args), "config": cfg, "stats": dict(stats), "aug_records": dict(augs),
            "domains": domains, "seconds": round(time.time() - t0, 1)}
    (out / "build_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
