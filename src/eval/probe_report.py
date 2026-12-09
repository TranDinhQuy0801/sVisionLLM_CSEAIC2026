"""Bảng chẩn đoán theo probe: probe nào làm model tụt điểm nhiều nhất so với `clean`.

    python -m src.eval.probe_report --pred outputs/preds/<run>_probes.jsonl --data data/probes/records.jsonl
    python -m src.eval.probe_report ... --out outputs/reports/<run>_probes.md   # ghi thêm bảng markdown

Δ ghép cặp: cùng một tài liệu gốc (group_id) + cùng task, lấy điểm probe trừ điểm clean rồi lấy
trung bình → loại bỏ nhiễu do nội dung tài liệu khác nhau. Chỉ đọc; dùng scorer gốc của BTC.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from src.eval import diagnostics, scorer
from src.eval.score import read_jsonl

PART1, PART2 = "part1_schema_guided", "part2_schema_induction"


def probe_rows(pred_path: Path, data_path: Path) -> list[dict]:
    refs, preds = read_jsonl(data_path), read_jsonl(pred_path)
    rows = []
    for sid, ref in refs.items():
        gt = json.loads(ref["ground_truth_json"])
        p = preds.get(sid)
        pred = p.get("pred") if p and isinstance(p.get("pred"), dict) else {}
        fn = scorer.score_part1_sample if ref["task"] == PART1 else scorer.score_part2_sample
        rows.append({"sample_id": sid, "task": ref["task"], "probe": ref["source"].removeprefix("probe_"),
                     "group_id": ref.get("group_id"), "metrics": fn(pred, gt), "prediction": p, "gt": gt,
                     "errors": diagnostics.classify_errors(ref["task"], pred, gt, p)})
    return rows


def probe_table(rows: list[dict]) -> list[dict]:
    """Một dòng mỗi probe: điểm, Δ ghép cặp so với clean, tỉ lệ JSON hỏng/cắt cụt, đếm lỗi."""
    by_probe = defaultdict(list)
    for r in rows:
        by_probe[r["probe"]].append(r)
    clean = {(r["group_id"], r["task"]): r["metrics"]["score"] for r in by_probe.get("clean", [])}
    table = []
    for probe, rs in by_probe.items():
        s = scorer.evaluate_predictions(rs)
        paired = [r["metrics"]["score"] - clean[(r["group_id"], r["task"])] for r in rs
                  if (r["group_id"], r["task"]) in clean]
        obs = [r["prediction"] for r in rs if r["prediction"]]
        errs = Counter(e for r in rs for e in r["errors"])
        ceil = scorer.evaluate_predictions([{"task": r["task"], "metrics": (
            scorer.score_part1_sample if r["task"] == PART1 else scorer.score_part2_sample)(r["gt"], r["gt"])} for r in rs])
        table.append({
            "probe": probe, "n": len(rs),
            "ceiling": ceil["final_score"],          # điểm tối đa đạt được (GT chấm với chính nó): null làm trần < 1
            "gap": ceil["final_score"] - s["final_score"],   # khoảng cách tới trần: ĐỌC CỘT NÀY, không bị nhiễu bởi trần
            "p1": s["score_p1"] if any(r["task"] == PART1 for r in rs) else None,
            "p2": s["score_p2"] if any(r["task"] == PART2 for r in rs) else None,
            "final": s["final_score"],
            "delta": mean(paired) if paired and probe != "clean" else 0.0,
            "invalid": sum(not p.get("valid_json", True) for p in obs) / len(rs),
            "trunc": sum(p.get("finish_reason") == "length" for p in obs) / len(rs),
            "missing": len(rs) - len(obs),
            "errors": " ".join(f"{k}={v}" for k, v in sorted(errs.items())),
        })
    table.sort(key=lambda t: -t["gap"])
    return table


def total_valid_confusion(rows: list[dict]) -> Counter:
    tv = Counter()
    for r in rows:
        if r["task"] == PART1 and isinstance(r["gt"].get("is_total_valid"), bool):
            pr = ((r["prediction"] or {}).get("pred") or {}).get("is_total_valid")
            tv[(r["gt"]["is_total_valid"], pr if isinstance(pr, bool) else "khác")] += 1
    return tv


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None, help="ghi bảng markdown")
    ap.add_argument("--worst", type=int, default=2, help="số mẫu tệ nhất in ra cho mỗi probe")
    args = ap.parse_args(argv)

    rows = probe_rows(args.pred, args.data)
    table = probe_table(rows)
    by_probe = defaultdict(list)
    for r in rows:
        by_probe[r["probe"]].append(r)

    f = lambda x: "  –  " if x is None else f"{x:.3f}"  # noqa: E731
    lines = ["| probe | n | P1 | P2 | Final* | trần | khoảng cách tới trần | Δ vs clean | JSON hỏng | cắt cụt | lỗi (số mẫu) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in table:
        lines.append(f"| {t['probe']} | {t['n']} | {f(t['p1'])} | {f(t['p2'])} | {f(t['final'])} | {t['ceiling']:.3f} | "
                     f"{t['gap']:.3f} | {t['delta']:+.3f} | {t['invalid']:.1%} | {t['trunc']:.1%} | {t['errors']} |")
    lines.append("\n*Final của probe chỉ có 1 task (p1_*) = điểm task đó; đọc cột Δ là chính.")
    lines.append("Mã lỗi: E1 JSON hỏng/cắt · E2 bịa giá trị cho ô trống · E3 key P2 sai · E4 sai 1–2 ký tự · "
                 "E5 lấy nhầm giá trị trường khác · E6 lỗi bảng · E7 sai is_total_valid")
    report = "\n".join(lines)
    print(report)

    # Riêng is_total_valid: model có đoán theo một phía không?
    tv = total_valid_confusion(rows)
    if tv:
        n = sum(tv.values())
        acc = (tv[(True, True)] + tv[(False, False)]) / n
        print(f"\n=== is_total_valid ({n} mẫu, mọi probe) · đúng {acc:.1%} ===")
        for g in (True, False):
            print(f"  GT={g!s:5}: đoán true={tv[(g, True)]} · false={tv[(g, False)]} · khác/thiếu={tv[(g, 'khác')]}")

    print("\n=== Mẫu tệ nhất mỗi probe (so với clean) ===")
    for t in table:
        rs = sorted(by_probe[t["probe"]], key=lambda r: r["metrics"]["score"])[: args.worst]
        for r in rs:
            raw = (r["prediction"] or {}).get("raw", "")
            print(f"[{t['probe']}] {r['sample_id']} score={r['metrics']['score']:.3f} lỗi={r['errors']}\n    raw: {raw[:220]!r}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report + "\n", encoding="utf-8")
        print(f"\nĐã ghi {args.out}")


if __name__ == "__main__":
    main()
