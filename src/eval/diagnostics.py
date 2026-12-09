"""T2 diagnostics (THO.md T2): independent of the official score."""
from __future__ import annotations

import math
from collections import defaultdict
from statistics import mean

import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy.optimize import linear_sum_assignment

from src.eval import scorer

PART1 = "part1_schema_guided"
PART2 = "part2_schema_induction"
ERROR_CODES = tuple(f"E{i}" for i in range(1, 8))
BATCH_AVERAGE = "batch_chat_wall_time_divided_by_num_samples"
MISSING = object()


def diagnostic_fields(pred, gt):
    """Align table rows as the scorer does, preserving explicit nulls and key paths.

    Returns flat predicted/reference values and whether table content or layout
    differs. A whole missing or extra table is also a table error.
    """
    pf, gf = {}, {}
    table_error = False

    def walk(p, g, path=()):
        nonlocal table_error
        if g is None:
            gf[path] = None
            if p is not MISSING:
                pf[path] = p
            return
        g_table = isinstance(g, list) and all(isinstance(row, dict) for row in g)
        p_table = isinstance(p, list) and all(isinstance(row, dict) for row in p)
        if g_table or p_table:
            if not (g_table and p_table) or len(p) != len(g):
                table_error = True
            pl, gl = (p if p_table else []), (g if g_table else [])
            if p_table and not pl:
                pf[path] = p
            if g_table and not gl:
                gf[path] = g
            pairs = []
            if pl and gl:
                similarity = np.array([
                    [sum(k in row and scorer.values_match(row[k], v) for k, v in ans.items())
                     / max(len(row), len(ans), 1) for ans in gl] for row in pl
                ])
                ri, ci = linear_sum_assignment(-similarity)
                pairs = list(zip(ri.tolist(), ci.tolist()))
            paired_p, paired_g = {i for i, _ in pairs}, {j for _, j in pairs}
            for i, j in pairs:
                if pl[i].keys() != gl[j].keys():
                    table_error = True
                before_p, before_g = set(pf), set(gf)
                walk(pl[i], gl[j], (*path, j))
                new_p, new_g = pf.keys() - before_p, gf.keys() - before_g
                if new_p != new_g or any(not scorer.values_match(pf[k], gf[k]) for k in new_p & new_g):
                    table_error = True
            for j, row in enumerate(gl):
                if j not in paired_g:
                    walk(MISSING, row, (*path, j))
            for i, row in enumerate(pl):
                if i not in paired_p:
                    walk(row, MISSING, (*path, ("extra_row", i)))
            return
        if isinstance(p, dict) or isinstance(g, dict):
            pm, gm = (p if isinstance(p, dict) else {}), (g if isinstance(g, dict) else {})
            if not pm and p is not MISSING:
                pf[path] = p
            if not gm and g is not MISSING:
                gf[path] = g
            for key in pm.keys() | gm.keys():
                walk(pm.get(key, MISSING), gm.get(key, MISSING), (*path, key))
            return
        if p is not MISSING:
            pf[path] = p
        if g is not MISSING:
            gf[path] = g

    # Root is an object, not a field for E2–E7.
    for key in pred.keys() | gt.keys():
        walk(pred.get(key, MISSING), gt.get(key, MISSING), (key,))
    return pf, gf, table_error


def classify_errors(task: str, pred: dict, gt: dict, prediction: dict | None) -> list[str]:
    """Label each symptom at most once per sample; samples may have several symptoms."""
    if prediction is None:
        return ["E1"]  # Missing output; scoring fallback is handled separately.
    found = set()
    if (prediction.get("valid_json") is False or prediction.get("pure_json") is False
            or prediction.get("finish_reason") == "length"):
        found.add("E1")
    pf, gf, table_error = diagnostic_fields(pred, gt)
    if (task == PART2 and not gt and pred) or any(
        value is None and key in pf and pf[key] is not None for key, value in gf.items()
    ):
        found.add("E2")
    if task == PART2 and pf.keys() - gf.keys():
        found.add("E3")
    if table_error:
        found.add("E6")
    for key in pf.keys() & gf.keys():
        p, g = pf[key], gf[key]
        if key[-1] == "is_total_valid" and type(g) is bool and type(p) is bool and p != g:
            found.add("E7")
        if type(p) is str and type(g) is str and max(len(p), len(g)) < 10:
            if 0 < Levenshtein.distance(p, g) <= 2 and not scorer.values_match(p, g):
                found.add("E4")
        if (task == PART1 and p is not None and not isinstance(p, (list, dict, bool))
                and not scorer.values_match(p, g)
                and any(other != key and type(p) is type(value) and p == value for other, value in gf.items())):
            found.add("E5")
    return sorted(found)


def summarize(rows: list[dict]) -> dict:
    report = scorer.evaluate_predictions(rows)
    p2 = [row["metrics"] for row in rows if row["task"] == PART2]
    report.update(
        score_p2_f1_schema=mean(m["f1_schema"] for m in p2) if p2 else 0.0,
        score_p2_f1_pair=mean(m["f1_pair"] for m in p2) if p2 else 0.0,
    )
    return report


def breakdown(rows: list[dict], field: str) -> dict:
    groups = defaultdict(list)
    for row in rows:
        value = row.get(field)
        groups[value if isinstance(value, str) and value else "unknown"].append(row)
    return {key: summarize(group) for key, group in sorted(groups.items())}


def operational_metrics(rows: list[dict], metadata: dict) -> dict:
    # Denominator is the planned evaluation set; missing output is not valid.
    # Timing cannot be invented for missing samples. Projections use observed rows only.
    predictions = [row["prediction"] for row in rows]
    observed = [p for p in predictions if p is not None]
    times = [p.get("latency_s") for p in observed]
    times = [t for t in times if type(t) in (int, float) and math.isfinite(t) and t >= 0]
    avg = mean(times) if times else None
    method = metadata.get("latency_method", "unverified")
    if not isinstance(method, str) or not method:
        method = "unverified"
    per_request = method in {"per_request", "per_request_wall_time"}
    return {
        "valid_json_rate": sum(p.get("valid_json") is True for p in observed) / len(rows),
        "pure_json_rate": sum(p.get("pure_json") is True for p in observed) / len(rows),
        "truncation_rate": sum(p.get("finish_reason") == "length" for p in observed) / len(rows),
        "finish_reason_observed": sum(isinstance(p.get("finish_reason"), str) for p in observed),
        "timed_samples": len(times),
        "latency_method": method,
        "avg_latency_s": avg,
        "p95_latency_s": float(np.percentile(times, 95)) if times and per_request else None,
        "projected_seconds_50": avg * 50 if avg is not None else None,
        "projected_seconds_100": avg * 100 if avg is not None else None,
    }
