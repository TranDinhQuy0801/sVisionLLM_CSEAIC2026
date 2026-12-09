"""T2: score T1 predictions with BTC metrics and separate diagnostics."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path

from src.eval import diagnostics, scorer
from src.eval.diagnostics import PART1, PART2


def read_jsonl(path: Path, *, contents: bytes | None = None) -> dict[str, dict]:
    """Read records in file order, refusing IDs that make the join ambiguous."""
    records = {}
    stream = path.open(encoding="utf-8") if contents is None else io.StringIO(contents.decode("utf-8"), newline=None)
    with stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            sample_id = record.get("sample_id")
            if not isinstance(sample_id, str) or not sample_id.strip():
                raise ValueError(f"{path}:{line_number}: missing or invalid sample_id")
            if sample_id in records:
                raise ValueError(f"{path}:{line_number}: duplicate sample_id {sample_id!r}")
            records[sample_id] = record
    return records


def read_metadata(pred_path: Path) -> dict:
    path = pred_path.with_suffix(".meta.json")
    if path == pred_path or not path.exists():
        return {}
    try:
        metadata = json.loads(path.read_bytes())
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{path}: invalid T1 metadata: {exc}") from exc
    if not isinstance(metadata, dict):
        raise ValueError(f"{path}: T1 metadata must be a JSON object")
    return metadata


def verify_reference(data_path: Path, contents: bytes, metadata: dict) -> dict:
    """Compare the bytes that T2 will score with the T1 input manifest digest."""
    actual_md5 = hashlib.md5(contents, usedforsecurity=False).hexdigest()
    check = {"path": str(data_path), "md5": actual_md5}
    if "data_files" not in metadata:
        return {**check, "status": "unverified", "reason": "no_t1_manifest_digest"}

    entries = metadata["data_files"]
    if not isinstance(entries, list) or not entries or any(
        not isinstance(entry, dict) or not isinstance(entry.get("md5"), str)
        or re.fullmatch(r"[0-9a-fA-F]{32}", entry["md5"]) is None for entry in entries
    ):
        raise ValueError("T1 metadata data_files must be a nonempty list of manifest MD5 digests")
    if len(entries) != 1:
        # --data takes a single reference manifest. Verifying one member of a
        # multi-manifest run would not verify the planned evaluation set.
        raise ValueError("T1 metadata lists multiple manifests; the T2 single-manifest check cannot verify this run. "
                         "Run T1/T2 separately per manifest or rerun T1 with one combined manifest.")
    expected_md5 = entries[0]["md5"].lower()
    if actual_md5 != expected_md5:
        raise ValueError(f"{data_path}: reference MD5 mismatch (T1: {expected_md5}; T2: {actual_md5}). "
                         "Use the original manifest or rerun T1 on the new manifest.")
    return {**check, "status": "verified", "t1_md5": expected_md5}


def score_files(pred_path: Path, data_path: Path, *, metadata: dict | None = None) -> dict:
    metadata = read_metadata(pred_path) if metadata is None else metadata
    contents = data_path.read_bytes()
    reference_check = verify_reference(data_path, contents, metadata)
    references = read_jsonl(data_path, contents=contents)
    if not references:
        raise ValueError(f"{data_path}: no reference records")
    predictions = read_jsonl(pred_path)
    unexpected = sorted(predictions.keys() - references.keys())
    if unexpected:
        raise ValueError(f"{pred_path}: unexpected sample_id(s) not in {data_path}: {', '.join(unexpected[:5])} (total: {len(unexpected)})")

    rows = []
    ceiling_rows = []
    missing_ids = []
    for sample_id, reference in references.items():
        task = reference.get("task")
        if task not in (PART1, PART2):
            raise ValueError(f"{data_path}: {sample_id}: unsupported task {task!r}")
        label = reference.get("ground_truth_json")
        try:
            ground_truth = json.loads(label) if isinstance(label, str) else None
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"{data_path}: {sample_id}: invalid ground_truth_json: {exc}") from exc
        if not isinstance(ground_truth, dict):
            raise ValueError(f"{data_path}: {sample_id}: ground_truth_json must be a JSON object encoded as a string")

        prediction = predictions.get(sample_id)
        if prediction is None:
            missing_ids.append(sample_id)
            pred = {}
        else:
            if prediction.get("task") != task:
                raise ValueError(f"{pred_path}: {sample_id}: prediction task does not match reference {task!r}")
            pred = prediction.get("pred")
            if not isinstance(pred, dict):
                raise ValueError(f"{pred_path}: {sample_id}: pred must be a JSON object")
            # Use T1's parsed object as-is. raw, valid_json, and pure_json are
            # independent diagnostic signals, not overrides for the BTC scorer.
        score_sample = scorer.score_part1_sample if task == PART1 else scorer.score_part2_sample
        metrics = score_sample(pred, ground_truth)
        ceiling_rows.append({"task": task, "metrics": score_sample(ground_truth, ground_truth)})
        rows.append({
            "sample_id": sample_id, "task": task, "metrics": metrics,
            "gt": ground_truth, "pred": pred, "prediction": prediction,
            "difficulty": reference.get("difficulty"), "domain": reference.get("domain"),
            "source": reference.get("source"),
            "error_codes": diagnostics.classify_errors(task, pred, ground_truth, prediction),
        })

    official = diagnostics.summarize(rows)
    ceiling = diagnostics.summarize(ceiling_rows)
    val_rows = [row for row in rows if row["source"] != "golden"]
    errors = Counter(code for row in rows for code in row["error_codes"])
    worst = sorted(rows, key=lambda row: (row["metrics"]["score"], row["sample_id"]))[:20]
    return {
        "reference_manifest": reference_check,
        "official_metrics": official,
        "validation_metrics": diagnostics.summarize(val_rows),
        "self_reference_metrics": ceiling,
        "normalized_to_ceiling": official["final_score"] / ceiling["final_score"] if ceiling["final_score"] else None,
        "operational_metrics": diagnostics.operational_metrics(rows, metadata),
        "breakdown_by_difficulty": diagnostics.breakdown(rows, "difficulty"),
        "breakdown_by_domain": diagnostics.breakdown(rows, "domain"),
        "breakdown_by_source": diagnostics.breakdown(rows, "source"),
        "error_taxonomy_counts": {code: errors[code] for code in diagnostics.ERROR_CODES},
        "error_count_unit": "samples_per_code; a sample may have multiple codes",
        "worst_samples": [
            {"sample_id": row["sample_id"], "task": row["task"], "source": row["source"],
             "score": row["metrics"]["score"], "gt": row["gt"], "pred": row["pred"],
             "error_codes": row["error_codes"], "prediction_missing": row["prediction"] is None}
            for row in worst
        ],
        "prediction_coverage": {
            "num_present": len(predictions),
            "num_missing": len(missing_ids),
            "missing_sample_ids": missing_ids,
        },
    }


def experiment_row(pred_path: Path, report: dict, metadata: dict) -> str:
    """Match the columns in EXPERIMENTS.md without editing the log."""
    official, operational = report["official_metrics"], report["operational_metrics"]
    # Do not use a Golden-only smoke run to populate the val columns.
    metrics = report["validation_metrics"]
    latency = operational["avg_latency_s"]
    sampling = metadata.get("sampling_params")
    notes = f"{official['num_samples']} evaluated; {report['prediction_coverage']['num_missing']} missing predictions"
    if report["reference_manifest"]["status"] != "verified":
        notes += "; reference manifest unverified"
    if metrics['num_samples'] != official['num_samples']:
        notes += f"; val columns exclude golden ({metrics['num_samples']} samples); validity/timing cover all inputs"
    row = [pred_path.stem, "", "", metadata.get("model", ""), "",
           metadata.get("system_prompt_path", ""), sampling.get("max_tokens", "") if isinstance(sampling, dict) else "",
           *(f"{metrics[key]:.6f}" for key in ("score_p1", "score_p2", "final_score")),
           f"{operational['valid_json_rate']:.2%}", f"{latency:.6f}" if latency is not None else "",
           "", "", notes]
    if not metrics['num_samples']:
        row[7:10] = ["", "", ""]
    return "| " + " | ".join(str(field).replace("|", r"\|").replace("\n", " ").replace("\r", " ") for field in row) + " |"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred", type=Path, required=True, help="T1 predictions JSONL")
    parser.add_argument("--data", type=Path, required=True, help="Reference JSONL")
    parser.add_argument("--out", type=Path, required=True, help="Path for the score report JSON")
    args = parser.parse_args(argv)
    try:
        if args.out.resolve() in (args.pred.resolve(), args.data.resolve(), args.pred.with_suffix(".meta.json").resolve()):
            raise ValueError("--out must not refer to a prediction, metadata, or reference file")
        metadata = read_metadata(args.pred)
        report = score_files(args.pred, args.data, metadata=metadata)
        log_row = experiment_row(args.pred, report, metadata)
        payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"T2 error: {exc}\n")

    metrics, coverage = report["official_metrics"], report["prediction_coverage"]
    if report["reference_manifest"]["status"] != "verified":
        print("WARN: reference manifest unverified; no T1 data digest. Do not use this score to compare runs.", file=sys.stderr)
    print(f"Scored {metrics['num_samples']} samples ({coverage['num_missing']} missing predictions)")
    print(f"P1={metrics['score_p1']:.6f}  P2={metrics['score_p2']:.6f}  Final={metrics['final_score']:.6f}")
    operational = report["operational_metrics"]
    print(f"Valid JSON={operational['valid_json_rate']:.2%} | Pure JSON={operational['pure_json_rate']:.2%} | Truncated={operational['truncation_rate']:.2%}")
    if operational["avg_latency_s"] is not None:
        print(f"Timing: {operational['avg_latency_s']:.4f} s/image estimate ({operational['latency_method']}; "
              f"{operational['timed_samples']} timed); 50/100 images: "
              f"{operational['projected_seconds_50']:.2f}/{operational['projected_seconds_100']:.2f} s")
    print("Errors by sample: " + " | ".join(f"{key}={value}" for key, value in report["error_taxonomy_counts"].items()))
    print(f"Report: {args.out}")
    print("EXPERIMENTS.md row:")
    print(log_row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
