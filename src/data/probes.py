"""Bộ "đầu dò" (probe) chẩn đoán điểm yếu của model: mỗi probe chỉ đổi ĐÚNG MỘT yếu tố so với `clean`.

    python -m src.data.probes --out data/probes --n 4          # 12 chủ đề × 4 tài liệu × 17 probe
    python -m src.data.probes --out data/probes --only clean photo handwriting

Ý tưởng: cùng một tài liệu gốc (cùng seed → cùng nội dung, cùng style) được sinh lại dưới nhiều
biến thể. So điểm từng probe với `clean` → yếu tố nào làm tụt điểm nhiều nhất là chỗ model đang
khuyết. Probe KHÔNG dùng để train (chỉ đo), và không đụng vào val đã chốt (md5 giữ nguyên).

Đầu ra (cùng định dạng CONTRACTS.md mục 1, chạy được thẳng bằng vllm_infer/score):
    data/probes/images/<probe>_<dom>_<i>.jpg
    data/probes/records.jsonl     (source = "probe_<tên>", split = "probe")
    data/probes/rejected.jsonl
    data/probes/build_meta.json
Đọc kết quả: python -m src.eval.probe_report --pred <pred.jsonl> --data data/probes/records.jsonl
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import re
import tempfile
import time
from collections import Counter
from pathlib import Path

from PIL import Image

from .compile import LabelError, compile_p1, compile_p2, negative_p1, normalize_key
from .degrade import degrade, jpeg, make_negative, photo, stamp
from .doc_ast import Field, Group, Table
from .domains import DOMAINS, inject_empty_field
from .occlude import apply_targets, occlude, pick_targets
from .qc import check_record, compact
from .render import Renderer, sample_style, to_html

TRAIN_VARIANTS = (1, 2, 3)

# tên → (mô tả, yếu tố thay đổi, độ khó ghi vào record, task sinh ra)
PROBES: dict[str, tuple[str, str, str]] = {
    "clean":        ("Đối chứng: bố cục train, làm nhiễu nhẹ", "easy", "both"),
    "layout4":      ("Bố cục chưa thấy khi train (variant 4)", "easy", "both"),
    "photo":        ("Ảnh chụp điện thoại: phối cảnh mạnh, nghiêng, bóng đổ, mờ chuyển động", "hard", "both"),
    "lowres":       ("Độ phân giải thấp: cạnh dài 500–620 px", "medium", "both"),
    "stamp_over":   ("2–3 con dấu đỏ đè lên nội dung", "medium", "both"),
    "handwriting":  ("Giá trị viết tay mực xanh trên mẫu in (font web)", "medium", "both"),
    "occl_glare":   ("1–3 giá trị bị lóa đèn che mất → nhãn null (đo bịa giá trị)", "medium", "both"),
    "occl_blur":    ("1–3 giá trị bị nhòe mờ → nhãn null", "medium", "both"),
    "occl_ink":     ("1–3 giá trị bị mực/bút xóa đè → nhãn null", "medium", "both"),
    "negative":     ("Ảnh hỏng toàn phần (trắng/mờ/cháy sáng) → P2 {} · P1 mọi trường null", "negative", "both"),
    "dense":        ("Chữ nhỏ, trang rộng (A4 dày đặc)", "medium", "both"),
    "long_table":   ("Bảng dài 18–35 dòng (output dài, dễ cắt cụt)", "easy", "both"),
    "label_para":   ("Nhãn trên ảnh đổi sang cách viết chưa gặp khi train", "easy", "both"),
    "empty_heavy":  ("~45% trường bị bỏ trống (kỷ luật null)", "easy", "both"),
    "p1_vikeys":    ("P1: key schema là tiếng Việt không dấu thay vì tiếng Anh", "easy", "p1"),
    "p1_nulls":     ("P1: 5–8 trường gây nhiễu (null) trong schema", "easy", "p1"),
    "p1_total":     ("P1: luôn có is_total_valid (đo riêng E7)", "easy", "p1"),
}

HAND_FONTS = ["Pangolin", "Patrick Hand", "Itim", "Dancing Script", "Charm"]  # đều có bộ ký tự tiếng Việt

# Đổi cách viết nhãn (thay theo cụm từ, không phân biệt hoa thường). Chỉ dùng cho probe label_para.
LABEL_SYN = [
    ("họ và tên", "Tên đầy đủ"), ("họ tên", "Tên người"), ("số điện thoại", "Liên hệ"), ("điện thoại", "Số máy"),
    ("sđt", "Di động"), ("địa chỉ", "Nơi cư trú"), ("ngày lập", "Lập ngày"), ("ngày", "Thời điểm"),
    ("số tiền", "Giá trị"), ("tổng cộng", "Tổng số"), ("tổng tiền", "Tổng giá trị"), ("thành tiền", "Tiền"),
    ("số lượng", "Khối lượng"), ("đơn giá", "Giá đơn vị"), ("tên hàng", "Mặt hàng"), ("ghi chú", "Lưu ý"),
    ("mã số thuế", "MST đơn vị"), ("mst", "Mã thuế"), ("số hóa đơn", "Hóa đơn số"), ("số phiếu", "Phiếu số"),
    ("số hợp đồng", "Hợp đồng số"), ("khách hàng", "Người mua"), ("nhân viên", "Người lao động"),
    ("chức vụ", "Vị trí"), ("email", "Thư điện tử"), ("lý do", "Nội dung"), ("bên a", "BÊN THỨ NHẤT"),
    ("bên b", "BÊN THỨ HAI"),
]


def seed_for(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


# ------------------------------------------------------------------ biến đổi Doc
def _labelled(doc):
    """Mọi đối tượng có thuộc tính label/title có thể đổi tên."""
    for it in doc.items:
        if isinstance(it, Field):
            yield it, "label"
        elif isinstance(it, Group):
            yield it, "label"
            for f in it.fields:
                yield f, "label"
        elif isinstance(it, Table):
            yield it, "title"
            for c in it.columns:
                yield c, "label"


def label_paraphrase(doc, rng):
    changed = 0
    for obj, attr in _labelled(doc):
        old = getattr(obj, attr)
        for pat, new in LABEL_SYN:
            if re.search(rf"(?<!\w){re.escape(pat)}(?!\w)", old, flags=re.I):
                setattr(obj, attr, re.sub(rf"(?<!\w){re.escape(pat)}(?!\w)", new, old, count=1, flags=re.I))
                changed += 1
                break
    if changed == 0:
        raise LabelError("không có nhãn nào đổi được")
    return doc


def empty_heavy(doc, rng, p=0.45):
    fields = [f for f in doc.all_fields() if f.value is not None]
    rng.shuffle(fields)
    for f in fields[2:]:  # giữ tối thiểu 2 trường có giá trị
        if rng.random() < p:
            f.value = None
    return doc


def long_table(doc, rng, make, dom, i, salt="long_table", rows=(18, 35)):
    tables = [it for it in doc.items if isinstance(it, Table)]
    if not tables:
        raise LabelError("chủ đề không có bảng")
    t = tables[0]
    target = rng.randint(*rows)
    k = 0
    while len(t.rows) < target and k < 60:
        k += 1
        other = make(random.Random(seed_for(salt, dom, i, k)))
        for ot in (x for x in other.items if isinstance(x, Table)):
            if len(ot.columns) == len(t.columns):
                t.rows.extend(ot.rows[: target - len(t.rows)])
                break
    if len(t.rows) < 12:
        raise LabelError("không gom đủ dòng cho bảng dài")
    doc.total_valid = None  # tổng in trên ảnh không còn khớp số dòng → không hỏi is_total_valid
    return doc


def vi_keys(doc):
    """P1 dùng key = normalize_key(nhãn) (tiếng Việt không dấu) thay cho key tiếng Anh."""
    for obj, attr in _labelled(doc):
        obj.sem = normalize_key(getattr(obj, attr))
    return doc


# ------------------------------------------------------------------ biến đổi ảnh
def lowres(rng, img):
    img = degrade(rng, img, "easy")
    w, h = img.size
    s = rng.randint(500, 620) / max(w, h)
    if s < 1:
        img = img.resize((max(64, round(w * s)), max(64, round(h * s))), Image.BILINEAR)
    return jpeg(rng, img, (75, 90))


def stamps_over(rng, img):
    for _ in range(rng.randint(2, 3)):
        img = stamp(rng, img, hard=True)
    return degrade(rng, img, "easy")


# ------------------------------------------------------------------ main
def build_one(probe, dom, i, renderer, tmp, out):
    make = DOMAINS[dom]
    base = random.Random(seed_for("probe-doc", dom, i))
    doc = inject_empty_field(make(base), base)
    variant = random.Random(seed_for("probe-var", dom, i)).choice(TRAIN_VARIANTS)
    prng = random.Random(seed_for("probe", probe, dom, i))

    if probe == "label_para":
        doc = label_paraphrase(doc, prng)
    elif probe == "empty_heavy":
        doc = empty_heavy(doc, prng)
    elif probe == "long_table":
        doc = long_table(doc, prng, make, dom, i)
    elif probe == "p1_total" and doc.total_valid is None:
        raise LabelError("chủ đề không có phép cộng tổng")
    if probe == "layout4":
        variant = 4

    compile_p2(doc)  # bắt LabelError trước khi render
    srng = random.Random(seed_for("probe-style", dom, i))
    style = sample_style(srng, doc, variant)
    hand = None
    if probe == "handwriting":
        hand = prng.choice(HAND_FONTS)
        style.update(webfont=hand, hand_values=True, ink=prng.choice(["#1b2a8f", "#0d2a6b", "#203a9a"]))
    if probe == "dense":
        style.update(fs=prng.randint(10, 11), width=prng.randint(1100, 1240), lh=1.3, pad=14)
    scale = random.Random(seed_for("probe-scale", dom, i)).choice([1.0, 1.25, 1.5])
    if probe == "lowres":
        scale = 1.0

    raw = tmp / "r.png"
    visible, boxes = renderer.render_boxes(to_html(doc, style), str(raw), scale)
    font_ok = renderer.webfont_ok(hand, scale) if hand else True
    with Image.open(raw) as im:
        img = im.convert("RGB")
    if probe.startswith("occl_"):
        targets = pick_targets(doc, visible, boxes, prng)
        if not targets:
            raise LabelError("không có giá trị nào che được an toàn")
        img = occlude(prng, img, [b for _, b in targets], kind=probe[5:])
        apply_targets(doc, targets)

    p2 = compile_p2(doc)
    p1_doc = vi_keys(copy.deepcopy(doc)) if probe == "p1_vikeys" else doc
    kw = {}
    if probe == "p1_nulls":
        kw["n_distract"] = (5, 8)
    if probe == "p1_total":
        kw["p_total"] = 1.0
    schema, p1 = compile_p1(p1_doc, random.Random(seed_for("probe-p1", dom, i)), **kw)

    drng = random.Random(seed_for("probe-degrade", probe, dom, i))
    if probe == "negative":
        img = make_negative(drng, img)
        p2, p1 = {}, negative_p1(schema)
    else:
        img = {"photo": photo, "lowres": lowres, "stamp_over": stamps_over}.get(probe, lambda r, x: degrade(r, x, "easy"))(drng, img)

    base_id = f"{probe}_{dom}_{i:03d}"
    rel = f"images/{base_id}.jpg"
    img.save(out / rel, "JPEG", quality=92)

    _, diff, tasks = PROBES[probe]
    common = {"image": rel, "domain": dom, "difficulty": diff, "source": f"probe_{probe}", "split": "probe",
              "group_id": f"probe|{dom}|{i}", "template_variant": variant}
    recs = []
    if tasks in ("both", "p2"):
        recs.append(dict(sample_id=f"{base_id}_p2", task="part2_schema_induction", schema_json=None,
                         ground_truth_json=compact(p2), **common))
    if tasks in ("both", "p1"):
        recs.append(dict(sample_id=f"{base_id}_p1", task="part1_schema_guided", schema_json=compact(schema),
                         ground_truth_json=compact(p1), **common))
    return recs, visible, font_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/probes")
    ap.add_argument("--n", type=int, default=4, help="số tài liệu gốc mỗi chủ đề")
    ap.add_argument("--only", nargs="*", default=None, help=f"chọn probe: {' '.join(PROBES)}")
    ap.add_argument("--domains", nargs="*", default=None)
    args = ap.parse_args()

    probes = args.only or list(PROBES)
    unknown = set(probes) - set(PROBES)
    assert not unknown, f"probe không tồn tại: {unknown}"
    if "clean" not in probes:
        print("[cảnh báo] thiếu probe 'clean' → không có mốc để so sánh")
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    domains = args.domains or list(DOMAINS)
    tmp = Path(tempfile.mkdtemp())
    renderer = Renderer()
    stats, fonts = Counter(), Counter()
    t0 = time.time()
    with open(out / "records.jsonl", "w", encoding="utf-8") as fo, open(out / "rejected.jsonl", "w", encoding="utf-8") as fr:
        for probe in probes:
            for dom in domains:
                for i in range(args.n):
                    try:
                        recs, visible, font_ok = build_one(probe, dom, i, renderer, tmp, out)
                    except LabelError as e:
                        stats[f"{probe}:skip"] += 1
                        fr.write(json.dumps({"probe": probe, "domain": dom, "i": i, "reason": str(e)}, ensure_ascii=False) + "\n")
                        continue
                    if probe == "handwriting":
                        fonts["loaded" if font_ok else "FALLBACK"] += 1
                    for r in recs:
                        errs = check_record(r, out, visible_text=visible)
                        if errs:
                            stats[f"{probe}:qc_reject"] += 1
                            fr.write(json.dumps({"sample_id": r["sample_id"], "reason": errs}, ensure_ascii=False) + "\n")
                            continue
                        fo.write(json.dumps(r, ensure_ascii=False) + "\n")
                        stats[f"{probe}:{r['task'][:5]}"] += 1
            print(f"[{probe}] {time.time() - t0:.0f}s · "
                  + " ".join(f"{k.split(':')[1]}={v}" for k, v in stats.items() if k.startswith(probe + ":")), flush=True)
    renderer.close()
    if fonts["FALLBACK"]:
        print(f"[CẢNH BÁO] {fonts['FALLBACK']} ảnh handwriting KHÔNG tải được font web (máy offline?) → kết quả probe này không đáng tin")
    meta = {"args": vars(args), "probes": {p: PROBES[p][0] for p in probes}, "stats": dict(stats),
            "handwriting_fonts": dict(fonts), "seconds": round(time.time() - t0, 1)}
    (out / "build_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
