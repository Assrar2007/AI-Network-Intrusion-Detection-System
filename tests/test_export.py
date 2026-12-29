import json

import pytest

from nids.evaluation import evaluate_model
from nids.export import (
    GENERAL_CAVEAT,
    SYNTHETIC_WARNING,
    metrics_csv,
    predictions_csv,
    report_markdown,
    results_json,
)
from nids.splitting import split_dataset
from nids.training import TrainingConfig, train_model


@pytest.fixture
def fitted(clean_frame):
    split = split_dataset(clean_frame, random_state=9)
    model = train_model(split, TrainingConfig(n_estimators=25),
                        dataset_name="demo.csv", is_synthetic=True)
    result = evaluate_model(model, split.X_test, split.y_test,
                            split_name="test")
    return model, split, [result]


def test_results_json_records_provenance_and_caveats(fitted):
    model, _, results = fitted
    payload = json.loads(results_json(model, results))
    assert payload["dataset"] == "demo.csv"
    assert payload["dataset_is_synthetic"] is True
    assert SYNTHETIC_WARNING in payload["caveats"]
    assert GENERAL_CAVEAT in payload["caveats"]
    assert payload["config"]["random_state"] == 42
    assert payload["results"][0]["split"] == "test"


def test_predictions_csv_omits_features_by_default(fitted):
    model, split, _ = fitted
    text = predictions_csv(model, split.X_test, split.y_test).decode()
    assert "predicted_class" in text and "actual_class" in text
    assert "feature_" not in text
    assert "# warning=" in text and "dataset_is_synthetic=True" in text


def test_predictions_csv_can_include_features_on_request(fitted):
    model, split, _ = fitted
    text = predictions_csv(model, split.X_test, split.y_test,
                           include_features=True).decode()
    assert f"feature_{model.feature_names[0]}" in text


def test_predictions_csv_row_count_matches_the_split(fitted):
    model, split, _ = fitted
    text = predictions_csv(model, split.X_test).decode()
    body = [line for line in text.splitlines() if not line.startswith("#")]
    assert len(body) - 1 == len(split.X_test)


def test_report_markdown_names_dataset_and_flags_synthetic(fitted):
    model, _, results = fitted
    text = report_markdown(model, results).decode()
    assert "demo.csv" in text
    assert SYNTHETIC_WARNING in text
    assert "does not capture or monitor network traffic" in text


def test_metrics_csv_has_one_row_per_result(fitted):
    _, _, results = fitted
    rows = metrics_csv(results).decode().strip().splitlines()
    assert len(rows) == len(results) + 1


# --- provenance, baselines, resampling, multi-class --------------------------

def test_results_json_carries_full_provenance(fitted):
    model, _, results = fitted
    prov = json.loads(results_json(model, results))["provenance"]
    for key in ("dataset_fingerprint", "rows_used", "split_strategy",
                "random_seed", "config_fingerprint", "positive_class",
                "raw_label_mapping", "software_versions"):
        assert key in prov
    assert prov["dataset_is_synthetic"] is True
    assert prov["live_traffic"] == "not implemented"
    assert prov["rows_used"] == sum(model.split_sizes.values())


def test_exports_include_baselines_and_resampling(clean_frame):
    from nids.resampling import repeated_evaluation
    from nids.training import train_baselines
    split = split_dataset(clean_frame, random_state=2)
    cfg = TrainingConfig(n_estimators=10)
    model = train_model(split, cfg, dataset_name="demo.csv", is_synthetic=False)
    res = [evaluate_model(model, split.X_test, split.y_test, split_name="test")]
    base = [evaluate_model(b, split.X_test, split.y_test, split_name="test")
            for b in train_baselines(split, cfg).values()]
    rs = repeated_evaluation(split, cfg, n_splits=3, n_repeats=1)
    payload = json.loads(results_json(model, res, baseline_results=base,
                                      resampling=rs))
    assert len(payload["results"]) == 3
    assert payload["repeated_resampling"]["folds"] == 3
    md = report_markdown(model, res, baseline_results=base, resampling=rs).decode()
    assert "Repeated resampling" in md and "Baseline" in md
    assert SYNTHETIC_WARNING not in md
    rows = metrics_csv(res + base).decode().strip().splitlines()
    assert len(rows) == 4 and "dataset_is_synthetic" in rows[0]


def test_synthetic_flag_survives_in_every_export(fitted):
    model, split, results = fitted
    assert "True" in metrics_csv(results).decode().splitlines()[1]
    assert report_markdown(model, results).decode().startswith(
        "# Evaluation summary\n\n> **" + SYNTHETIC_WARNING)
    assert "dataset_is_synthetic=True" in predictions_csv(model, split.X_test).decode()


def test_predictions_header_states_features_and_score_caveat(fitted):
    model, split, _ = fitted
    text = predictions_csv(model, split.X_test).decode()
    assert "# features_included=False" in text
    assert "uncalibrated" in text


def test_multiclass_exports(synthetic_frame):
    from nids.schema import GENERIC_SCHEMA
    from nids.validation import validate_dataframe
    frame = synthetic_frame.copy()
    frame.loc[frame.index[:150], "label"] = "SYNTHETIC-SCAN"
    clean, rep = validate_dataframe(frame, GENERIC_SCHEMA, binary_labels=False)
    names = {v: k for k, v in rep.label_mapping.items()}
    split = split_dataset(clean)
    model = train_model(split, TrainingConfig(n_estimators=10), class_names=names,
                        positive_class=None, raw_label_mapping=rep.raw_label_mapping,
                        is_synthetic=True, dataset_name="demo")
    res = [evaluate_model(model, split.X_test, split.y_test, split_name="test")]
    payload = json.loads(results_json(model, res))
    assert payload["provenance"]["positive_class"] is None
    assert len(payload["results"][0]["per_class"]) == 3
    text = predictions_csv(model, split.X_test, split.y_test).decode()
    assert "score_SYNTHETIC-SCAN" in text
    assert "n/a (multi-class)" in report_markdown(model, res).decode()
