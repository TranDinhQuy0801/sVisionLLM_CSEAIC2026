"""T2: symptom-level diagnostics and report fields, with no GPU or downloads."""
import json

import pytest

from src.eval import diagnostics as d, score

OK = {"valid_json": True, "pure_json": True, "finish_reason": "stop"}


@pytest.mark.parametrize("code, task, pred, gt, flags", [
    ("E1", d.PART1, {}, {}, {"pure_json": False}),
    ("E1", d.PART2, {}, {}, {"valid_json": False}),
    ("E1", d.PART2, {}, {}, {"finish_reason": "length"}),
    ("E2", d.PART1, {"bank": "không có"}, {"bank": None}, {}),
    ("E2", d.PART1, {"bank": {}}, {"bank": None}, {}),
    ("E2", d.PART2, {"document_title": None}, {}, {}),
    ("E3", d.PART2, {"sdtLienHe": "089"}, {"sdt_lien_he": "089"}, {}),
    ("E4", d.PART1, {"ref": "01O3"}, {"ref": "0103"}, {}),
    ("E5", d.PART1, {"ben_a": {"mst": "567890"}}, {"ben_a": {"mst": "123456"}, "ben_b": {"mst": "567890"}}, {}),
    ("E6", d.PART2, {"items": [{"name": "A"}]}, {"items": [{"name": "A"}, {"name": "B"}]}, {}),
    ("E6", d.PART2, {"items": [{"wrong_col": "A"}]}, {"items": [{"name": "A"}]}, {}),
    ("E6", d.PART1, {"items": [{"sl": "2"}]}, {"items": [{"sl": "3"}]}, {}),
    ("E7", d.PART1, {"is_total_valid": False}, {"is_total_valid": True}, {}),
])
def test_each_required_error_code(code, task, pred, gt, flags):
    assert code in d.classify_errors(task, pred, gt, OK | flags)


def test_no_false_positive_for_reordered_table_null_and_unambiguous_boolean():
    gt = {"ghi_chu": None, "items": [{"id": "AB", "amount": "1"}, {"id": "XY", "amount": "9"}],
          "is_total_valid": False}
    assert d.classify_errors(d.PART2, gt | {"items": gt["items"][::-1]}, gt, OK) == []
    assert "E7" not in d.classify_errors(d.PART1, {"is_total_valid": "false"}, {"is_total_valid": False}, OK)
    assert d.classify_errors(d.PART2, {"items": []}, {"items": []}, OK) == []
    assert d.classify_errors(d.PART2, {}, {}, OK) == []
    assert d.classify_errors(d.PART2, {}, {}, None) == ["E1"]


def test_labels_accumulate_once_per_sample():
    pred = {"unexpected": "x", "unexpected2": "y"}
    assert d.classify_errors(d.PART2, pred, {}, OK | {"pure_json": False}) == ["E1", "E2", "E3"]
    assert d.classify_errors(d.PART1, {"asked_but_empty": "789"}, {"asked_but_empty": None, "other": "789"}, OK) == ["E2", "E5"]


def test_operational_rates_and_only_measured_p95():
    rows = [{"prediction": OK | {"latency_s": 1.0}},
            {"prediction": OK | {"latency_s": 3.0, "pure_json": False, "finish_reason": "length"}},
            {"prediction": None}]
    report = d.operational_metrics(rows, {"latency_method": d.BATCH_AVERAGE})
    assert report["valid_json_rate"] == pytest.approx(2 / 3)
    assert report["pure_json_rate"] == report["truncation_rate"] == pytest.approx(1 / 3)
    assert report["timed_samples"] == report["finish_reason_observed"] == 2
    assert report["avg_latency_s"] == 2.0
    assert report["p95_latency_s"] is None
    assert report["projected_seconds_50"] == 100 and report["projected_seconds_100"] == 200
    assert d.operational_metrics(rows, {})["p95_latency_s"] is None
    assert d.operational_metrics(rows, {"latency_method": "per_request"})["p95_latency_s"] == pytest.approx(2.9)
    assert d.operational_metrics([{"prediction": None}], {})["projected_seconds_100"] is None


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def test_cli_emits_report_top_twenty_and_experiment_row_without_mixing_golden(tmp_path, capsys):
    data, pred, out = (tmp_path / name for name in ("val.jsonl", "run1.jsonl", "scores.json"))
    refs, preds = [], []
    for i in range(23):
        sample_id = f"{i:02}_p1"
        golden = i == 22
        gt = {"deposit_amount": "20.000.000 đ"}
        refs.append(dict(sample_id=sample_id, task=d.PART1, ground_truth_json=json.dumps(gt),
                         difficulty="easy" if golden else "hard", domain="bien_nhan_dat_coc",
                         source="golden" if golden else "synth_v1"))
        if i == 0:
            continue  # Missing prediction must not look like an actual response.
        obj = gt if golden else {"deposit_amount": "wrong"}
        preds.append(dict(OK, sample_id=sample_id, task=d.PART1, pred=obj, raw=json.dumps(obj), latency_s=0.25))
    write_jsonl(data, refs)
    write_jsonl(pred, preds[::-1])
    meta = {"model": "demo|model", "latency_method": d.BATCH_AVERAGE,
            "system_prompt_path": "prompts/system.txt", "sampling_params": {"max_tokens": 2048}}
    pred.with_suffix(".meta.json").write_text(json.dumps(meta), encoding="utf-8")
    assert score.main(["--pred", str(pred), "--data", str(data), "--out", str(out)]) == 0
    report = json.loads(out.read_bytes())
    assert report["official_metrics"]["num_samples"] == 23
    assert report["official_metrics"]["final_score"] == pytest.approx(1 / 23)
    assert report["self_reference_metrics"]["final_score"] == 1.0
    assert report["normalized_to_ceiling"] == pytest.approx(1 / 23)
    assert report["validation_metrics"]["num_samples"] == 22 and report["validation_metrics"]["final_score"] == 0.0
    assert report["breakdown_by_difficulty"]["hard"]["num_samples"] == 22
    assert report["breakdown_by_domain"]["bien_nhan_dat_coc"]["num_samples"] == 23
    assert report["breakdown_by_source"]["golden"]["num_samples"] == 1
    assert report["breakdown_by_source"]["golden"]["final_score"] == 1.0
    assert report["error_taxonomy_counts"] == {code: int(code == "E1") for code in d.ERROR_CODES}
    assert report["operational_metrics"]["valid_json_rate"] == pytest.approx(22 / 23)
    assert report["operational_metrics"]["p95_latency_s"] is None
    worst = report["worst_samples"]
    assert [row["sample_id"] for row in worst] == [f"{i:02}_p1" for i in range(20)]
    assert worst[0]["prediction_missing"] and worst[0]["pred"] == {}
    assert worst[1]["gt"] == {"deposit_amount": "20.000.000 đ"}
    text = capsys.readouterr().out
    assert "Timing:" in text and "EXPERIMENTS.md row:" in text
    assert "run1" in text and r"demo\|model" in text and "| 2048 | 0.000000 | 0.000000 | 0.000000 |" in text


def test_golden_only_run_keeps_val_columns_empty(tmp_path):
    pred, data = tmp_path / "golden.jsonl", tmp_path / "data.jsonl"
    write_jsonl(data, [dict(sample_id="g_p2", task=d.PART2, ground_truth_json="{}", source="golden")])
    write_jsonl(pred, [dict(OK, sample_id="g_p2", task=d.PART2, pred={})])
    report = score.score_files(pred, data)
    assert report["validation_metrics"]["num_samples"] == 0
    assert [cell.strip() for cell in score.experiment_row(pred, report, {}).split("|")[1:-1]][7:10] == ["", "", ""]
