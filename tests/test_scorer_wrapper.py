"""T2 score parity on CPU with temporary T1 and reference JSONL files."""
import hashlib
import json
from statistics import mean

import pytest

from src.eval import score, scorer

P1 = "part1_schema_guided"
P2 = "part2_schema_induction"


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


def reference(sample_id, task, answer):
    return {
        "sample_id": sample_id, "task": task, "image": "images/example.png",
        "schema_json": '{"deposit_amount":"string | null"}' if task == P1 else None,
        "ground_truth_json": json.dumps(answer, ensure_ascii=False),
        "domain": "bien_nhan_dat_coc", "difficulty": "easy", "source": "synth_v1",
    }


def prediction(sample_id, task, pred, raw=None):
    if raw is None:
        raw = json.dumps(pred, ensure_ascii=False)
    return {
        "sample_id": sample_id, "task": task, "pred": pred, "raw": raw,
        "valid_json": bool(raw), "pure_json": bool(raw), "finish_reason": "stop",
        "n_output_tokens": 3, "latency_s": 0.25,
    }


def invoke(tmp_path, refs, preds, capsys):
    data = write_jsonl(tmp_path / "val.jsonl", refs)
    pred = write_jsonl(tmp_path / "pred.jsonl", preds)
    out = tmp_path / "scores" / "run.json"
    assert score.main(["--data", str(data), "--pred", str(pred), "--out", str(out)]) == 0
    return json.loads(out.read_bytes()), capsys.readouterr().out


def test_mixed_tasks_match_btc_with_reordered_predictions_and_missing_record(tmp_path, capsys):
    gt_p1 = {"deposit_amount": "20.000.000 đ", "bank_swift_code": None}
    gt_p2 = {"ben_a": {"ho_ten": "An"}, "items": [{"ma": "A1"}, {"ma": "B2"}]}
    p1_pred = {"deposit_amount": "100.000.000 đ"}
    p2_pred = {"ben_a": {"ho_ten": "An"}, "items": [{"ma": "B2"}, {"ma": "A1"}]}
    refs = [reference("wrong_p1", P1, gt_p1), reference("table_p2", P2, gt_p2),
            reference("missing_p1", P1, gt_p1), reference("correct_p1", P1, gt_p1)]
    preds = [prediction("correct_p1", P1, gt_p1), prediction("table_p2", P2, p2_pred),
             prediction("wrong_p1", P1, p1_pred)]
    # T2 consumes pred, not raw: the parser and pure-JSON audit are owned by T1.
    preds[1].update(raw="```json\n" + preds[1]["raw"] + "\n```", pure_json=False)
    report, stdout = invoke(tmp_path, refs, preds, capsys)
    p2 = scorer.score_part2_sample(p2_pred, gt_p2)
    expected = scorer.evaluate_predictions([
        {"task": P1, "metrics": scorer.score_part1_sample(p1_pred, gt_p1)},
        {"task": P2, "metrics": p2},
        {"task": P1, "metrics": scorer.score_part1_sample({}, gt_p1)},
        {"task": P1, "metrics": scorer.score_part1_sample(gt_p1, gt_p1)},
    ])
    metrics = report["official_metrics"]
    assert metrics["num_samples"] == expected["num_samples"] == 4
    for key in ("score_p1", "score_p2", "final_score"):
        assert metrics[key] == pytest.approx(expected[key], abs=1e-10, rel=0)
    assert metrics["score_p2_f1_schema"] == p2["f1_schema"]
    assert metrics["score_p2_f1_pair"] == p2["f1_pair"]
    assert report["prediction_coverage"] == {"num_present": 3, "num_missing": 1, "missing_sample_ids": ["missing_p1"]}
    assert "Scored 4 samples (1 missing predictions)" in stdout


def test_missing_negative_is_reported_separately_from_explicit_empty_and_parse_failure(tmp_path, capsys):
    ids = ("missing_p2", "empty_p2", "invalid_p2")
    report, _ = invoke(tmp_path, [reference(i, P2, {}) for i in ids], [
        prediction("empty_p2", P2, {}, raw="{}"), prediction("invalid_p2", P2, {}, raw=""),
    ], capsys)
    # BTC sees {} in all three rows, but coverage only counts actual T1 records.
    assert report["official_metrics"]["score_p2"] == scorer.score_part2_sample({}, {})["score"]
    assert report["prediction_coverage"] == {"num_present": 2, "num_missing": 1, "missing_sample_ids": ["missing_p2"]}


def test_synthetic_gt_vs_gt_keeps_native_null_ceiling(tmp_path, capsys):
    p1 = {"deposit_amount": "20.000.000 đ"}
    p2_examples = [{"ghi_chu": None, "so_phieu": "GS-01"}, {"so_phieu": "GS-02"}]
    refs = [reference("sample_p1", P1, p1)] + [reference(f"example_{i}_p2", P2, gt) for i, gt in enumerate(p2_examples)]
    preds = [prediction("sample_p1", P1, p1)] + [prediction(f"example_{i}_p2", P2, gt) for i, gt in enumerate(p2_examples)]
    report, _ = invoke(tmp_path, refs, preds, capsys)
    p2_expected = [scorer.score_part2_sample(gt, gt) for gt in p2_examples]
    metrics = report["official_metrics"]
    assert metrics["score_p1"] == 1.0
    assert metrics["score_p2"] == pytest.approx(mean(m["score"] for m in p2_expected), abs=1e-10, rel=0)
    assert metrics["score_p2"] < 1.0
    assert metrics["score_p2_f1_schema"] == mean(m["f1_schema"] for m in p2_expected)
    assert metrics["score_p2_f1_pair"] == mean(m["f1_pair"] for m in p2_expected)


def test_empty_prediction_file_still_scores_every_reference(tmp_path, capsys):
    gt = {"deposit_amount": "20.000.000 đ"}
    report, _ = invoke(tmp_path, [reference("absent_p1", P1, gt)], [], capsys)
    metrics = report["official_metrics"]
    assert metrics["num_samples"] == 1
    assert metrics["final_score"] == scorer.score_part1_sample({}, gt)["score"]
    assert metrics["score_p2_f1_schema"] == metrics["score_p2_f1_pair"] == 0.0
    assert report["prediction_coverage"]["missing_sample_ids"] == ["absent_p1"]


@pytest.mark.parametrize("problem, message", [
    ("duplicate-reference", "duplicate sample_id"), ("duplicate-prediction", "duplicate sample_id"),
    ("unexpected-id", "unexpected sample_id"), ("wrong-task", "prediction task does not match"),
    ("bad-pred", "pred must be a JSON object"), ("bad-reference", "ground_truth_json must be"),
    ("bad-jsonl", "invalid JSON"), ("empty-reference", "no reference records"),
])
def test_rejects_ambiguous_or_invalid_inputs_without_writing_report(tmp_path, capsys, problem, message):
    ref = reference("a_p1", P1, {"deposit_amount": "20.000.000 đ"})
    pred = prediction("a_p1", P1, {})
    refs, preds = [ref], [pred]
    if problem == "duplicate-reference":
        refs.append(ref)
    if problem == "duplicate-prediction":
        preds.append(pred)
    if problem == "unexpected-id":
        pred["sample_id"] = "other_p1"
    if problem == "wrong-task":
        pred["task"] = P2
    if problem == "bad-pred":
        pred["pred"] = []
    if problem == "bad-reference":
        ref["ground_truth_json"] = []
    if problem == "empty-reference":
        refs.clear()
    data = write_jsonl(tmp_path / "val.jsonl", refs)
    pred_path = write_jsonl(tmp_path / "pred.jsonl", preds)
    if problem == "bad-jsonl":
        pred_path.write_text("{\n", encoding="utf-8")
    out = tmp_path / "run.json"
    with pytest.raises(SystemExit) as exc:
        score.main(["--data", str(data), "--pred", str(pred_path), "--out", str(out)])
    assert exc.value.code == 1
    assert message in capsys.readouterr().err
    assert not out.exists()


def test_refuses_to_overwrite_an_input(tmp_path, capsys):
    data = write_jsonl(tmp_path / "val.jsonl", [reference("a_p1", P1, {})])
    pred = write_jsonl(tmp_path / "pred.jsonl", [prediction("a_p1", P1, {})])
    original = data.read_bytes()
    with pytest.raises(SystemExit) as exc:
        score.main(["--data", str(data), "--pred", str(pred), "--out", str(data)])
    assert exc.value.code == 1
    assert "must not refer" in capsys.readouterr().err
    assert data.read_bytes() == original


def manifest_md5(path):
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


@pytest.fixture
def manifest_check_inputs(tmp_path):
    answer = {"deposit_amount": "20.000.000 đ"}
    data = write_jsonl(tmp_path / "val.jsonl", [reference("a_p1", P1, answer)])
    pred = write_jsonl(tmp_path / "pred.jsonl", [prediction("a_p1", P1, answer)])
    out = tmp_path / "scores.json"
    return data, pred, out


def write_run_metadata(pred, entries):
    pred.with_suffix(".meta.json").write_text(json.dumps({"data_files": entries}), encoding="utf-8")


@pytest.mark.parametrize("rename", [False, True])
def test_manifest_bytes_match_even_with_a_different_path(manifest_check_inputs, capsys, rename):
    data, pred, out = manifest_check_inputs
    digest = manifest_md5(data)
    write_run_metadata(pred, [{"path": str(data), "md5": digest}])
    if rename:
        data = data.rename(data.with_name("frozen_val_copy.jsonl"))
    assert score.main(["--data", str(data), "--pred", str(pred), "--out", str(out)]) == 0
    report = json.loads(out.read_bytes())
    assert report["official_metrics"]["final_score"] == 1.0
    assert report["reference_manifest"] == {"path": str(data), "md5": digest, "t1_md5": digest, "status": "verified"}
    assert "unverified" not in capsys.readouterr().err


def test_manifest_rejects_changed_labels_even_with_the_same_id(manifest_check_inputs, capsys):
    data, pred, out = manifest_check_inputs
    old_md5 = manifest_md5(data)
    write_run_metadata(pred, [{"path": str(data), "md5": old_md5}])
    write_jsonl(data, [reference("a_p1", P1, {"deposit_amount": "90.000.000 đ"})])
    new_md5 = manifest_md5(data)
    assert old_md5 != new_md5
    with pytest.raises(SystemExit) as exc:
        score.main(["--data", str(data), "--pred", str(pred), "--out", str(out)])
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "reference MD5 mismatch" in err and old_md5 in err and new_md5 in err
    assert not out.exists()


def test_missing_manifest_digest_labels_report_as_debug_only(manifest_check_inputs, capsys):
    data, pred, out = manifest_check_inputs
    assert score.main(["--data", str(data), "--pred", str(pred), "--out", str(out)]) == 0
    report = json.loads(out.read_bytes())
    assert report["reference_manifest"] == {
        "path": str(data), "md5": manifest_md5(data), "status": "unverified", "reason": "no_t1_manifest_digest",
    }
    captured = capsys.readouterr()
    assert "Do not use this score to compare runs." in captured.err
    assert "reference manifest unverified" in captured.out


@pytest.mark.parametrize("bad_entries, expected_error", [
    ([], "nonempty list"),
    ([{"path": "val.jsonl"}], "nonempty list"),
    ([{"md5": "not-a-digest"}], "nonempty list"),
    ([{"md5": "0" * 32}, {"md5": "1" * 32}], "multiple manifests"),
])
def test_bad_or_multiple_manifest_entries_are_not_verified(manifest_check_inputs, bad_entries, expected_error):
    data, pred, _ = manifest_check_inputs
    write_run_metadata(pred, bad_entries)
    with pytest.raises(ValueError, match=expected_error):
        score.score_files(pred, data)
