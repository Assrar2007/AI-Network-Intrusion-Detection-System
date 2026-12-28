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
