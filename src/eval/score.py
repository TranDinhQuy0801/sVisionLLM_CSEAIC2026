"""T2 core: join T1 predictions to reference records and call the BTC scorer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from src.eval import scorer

PART1 = "part1_schema_guided"
PART2 = "part2_schema_induction"


def read_jsonl(path: Path) -> dict[str, dict]:
    """Read records in file order, refusing IDs that make the join ambiguous."""
    records = {}
    with path.open(encoding="utf-8") as stream:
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


def score_files(pred_path: Path, data_path: Path) -> dict:
    references = read_jsonl(data_path)
    if not references:
        raise ValueError(f"{data_path}: no reference records")
    predictions = read_jsonl(pred_path)
    unexpected = sorted(predictions.keys() - references.keys())
    if unexpected:
        raise ValueError(f"{pred_path}: unexpected sample_id(s) not in {data_path}: {', '.join(unexpected[:5])} (total: {len(unexpected)})")

    official_rows = []
    p2_rows = []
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

        if sample_id not in predictions:
            missing_ids.append(sample_id)
            pred = {}
        else:
            prediction = predictions[sample_id]
            if prediction.get("task") != task:
                raise ValueError(f"{pred_path}: {sample_id}: prediction task does not match reference {task!r}")
            pred = prediction.get("pred")
            if not isinstance(pred, dict):
                raise ValueError(f"{pred_path}: {sample_id}: pred must be a JSON object")
            # Use T1's parsed object as-is. raw, valid_json, and pure_json are
            # independent diagnostic signals, not overrides for the BTC scorer.
        if task == PART1:
            metrics = scorer.score_part1_sample(pred, ground_truth)
        else:
            metrics = scorer.score_part2_sample(pred, ground_truth)
            p2_rows.append(metrics)
        official_rows.append({"task": task, "metrics": metrics})

    official = scorer.evaluate_predictions(official_rows)
    # No P2 examples: zero matches the scorer's convention for score_p2.
    official["score_p2_f1_schema"] = mean(m["f1_schema"] for m in p2_rows) if p2_rows else 0.0
    official["score_p2_f1_pair"] = mean(m["f1_pair"] for m in p2_rows) if p2_rows else 0.0
    return {
        "official_metrics": official,
        "prediction_coverage": {
            "num_present": len(predictions),
            "num_missing": len(missing_ids),
            "missing_sample_ids": missing_ids,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred", type=Path, required=True, help="T1 predictions JSONL")
    parser.add_argument("--data", type=Path, required=True, help="Reference JSONL")
    parser.add_argument("--out", type=Path, required=True, help="Path for the score report JSON")
    args = parser.parse_args(argv)
    try:
        if args.out.resolve() in (args.pred.resolve(), args.data.resolve()):
            raise ValueError("--out must not refer to a prediction or reference file")
        report = score_files(args.pred, args.data)
        payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"T2 error: {exc}\n")

    metrics, coverage = report["official_metrics"], report["prediction_coverage"]
    print(f"Scored {metrics['num_samples']} samples ({coverage['num_missing']} missing predictions)")
    print(f"P1={metrics['score_p1']:.6f}  P2={metrics['score_p2']:.6f}  Final={metrics['final_score']:.6f}")
    print(f"Report: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
