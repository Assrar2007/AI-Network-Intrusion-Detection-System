import numpy as np
import pandas as pd
import pytest

from nids.evaluation import (
    METRIC_GLOSSARY,
    comparison_table,
    evaluate,
    evaluate_model,
    threshold_table,
)
from nids.splitting import split_dataset
from nids.training import TrainingConfig, train_model


def test_perfect_predictions_score_one():
    y = np.array([0, 0, 1, 1])
    result = evaluate(y, y, model_label="m", split_name="test",
                      dataset_name="d", is_synthetic=True)
    assert result.headline["accuracy"] == 1.0
    assert result.headline["f1"] == 1.0
    assert result.headline["mcc"] == 1.0


def test_metrics_match_a_hand_computed_case():
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_pred = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    result = evaluate(y_true, y_pred, model_label="m", split_name="test",
                      dataset_name="d", is_synthetic=True)
    # TP=3, FP=1, FN=1 -> precision 0.75, recall 0.75, accuracy 6/8
    assert result.headline["precision"] == pytest.approx(0.75)
    assert result.headline["recall"] == pytest.approx(0.75)
    assert result.headline["accuracy"] == pytest.approx(0.75)


def test_accuracy_is_high_but_recall_zero_for_a_majority_predictor():
    y_true = np.array([0] * 95 + [1] * 5)
    y_pred = np.zeros(100, dtype=int)
    result = evaluate(y_true, y_pred, model_label="majority",
                      split_name="test", dataset_name="d", is_synthetic=True)
    assert result.headline["accuracy"] == pytest.approx(0.95)
    assert result.headline["recall"] == 0.0
    assert result.headline["balanced_accuracy"] == pytest.approx(0.5)


def test_confusion_matrix_orientation_is_actual_by_predicted():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    result = evaluate(y_true, y_pred, model_label="m", split_name="test",
                      dataset_name="d", is_synthetic=False)
    assert result.confusion.loc["benign", "attack"] == 1  # one false alarm
    assert result.confusion.loc["attack", "attack"] == 2
    assert result.confusion.index.name == "actual"


def test_curves_and_base_rate_note_appear_with_scores():
    rng = np.random.default_rng(0)
    y_true = np.array([0] * 80 + [1] * 20)
    y_score = np.clip(y_true * 0.6 + rng.normal(0, 0.2, 100), 0, 1)
    result = evaluate(y_true, (y_score > 0.5).astype(int), y_score=y_score,
                      model_label="m", split_name="test", dataset_name="d",
                      is_synthetic=False)
    assert "roc_auc" in result.headline and "pr_auc" in result.headline
    assert result.roc_curve is not None and result.pr_curve is not None
    assert result.positive_rate == pytest.approx(0.2)
    assert any("base rate" in n for n in result.notes)


def test_curves_are_absent_without_scores():
    y = np.array([0, 1] * 20)
    result = evaluate(y, y, model_label="m", split_name="test",
                      dataset_name="d", is_synthetic=False)
    assert result.roc_curve is None and "roc_auc" not in result.headline


def test_multiclass_uses_macro_averaging():
    y_true = np.array([0, 1, 2] * 10)
    y_pred = np.array([0, 1, 2] * 10)
    result = evaluate(y_true, y_pred, model_label="m", split_name="test",
                      dataset_name="d", is_synthetic=False,
                      class_names={0: "a", 1: "b", 2: "c"})
    assert len(result.per_class) == 3
    assert result.headline["f1"] == 1.0


def test_empty_split_is_reported_not_crashed():
    result = evaluate([], [], model_label="m", split_name="test",
                      dataset_name="d", is_synthetic=False)
    assert result.n_rows == 0 and result.headline == {}
    assert result.notes


def test_provenance_names_the_dataset_and_flags_synthetic():
    result = evaluate([0, 1], [0, 1], model_label="rf", split_name="test",
                      dataset_name="demo", is_synthetic=True)
    assert "demo" in result.provenance()
    assert "SYNTHETIC" in result.provenance()


def test_every_headline_metric_has_a_glossary_entry():
    rng = np.random.default_rng(1)
    y_true = rng.integers(0, 2, 100)
    score = rng.random(100)
    result = evaluate(y_true, (score > 0.5).astype(int), y_score=score,
                      model_label="m", split_name="test", dataset_name="d",
                      is_synthetic=True)
    assert set(result.headline) <= set(METRIC_GLOSSARY)


def test_threshold_table_trades_recall_for_precision():
    rng = np.random.default_rng(2)
    y_true = np.array([0] * 70 + [1] * 30)
    score = np.clip(y_true * 0.5 + rng.normal(0, 0.25, 100), 0, 1)
    table = threshold_table(y_true, score)
    assert table["flagged"].is_monotonic_decreasing
    assert table["recall"].is_monotonic_decreasing


def test_evaluate_model_and_comparison_table(clean_frame):
    split = split_dataset(clean_frame, random_state=5)
    model = train_model(split, TrainingConfig(n_estimators=30),
                        dataset_name="demo", is_synthetic=True)
    val = evaluate_model(model, split.X_val, split.y_val,
                         split_name="validation")
    test = evaluate_model(model, split.X_test, split.y_test, split_name="test")
    table = comparison_table([val, test])
    assert len(table) == 2
    assert {"model", "split", "accuracy", "f1"} <= set(table.columns)


# --- explicit metric behaviour, thresholds, calibration ----------------------

from nids.evaluation import calibration_check  # noqa: E402


def test_threshold_table_reports_error_counts():
    y = np.array([0, 0, 0, 1, 1])
    score = np.array([0.1, 0.4, 0.7, 0.6, 0.9])
    table = threshold_table(y, score, steps=19)
    row = table.loc[table["threshold"] == 0.5].iloc[0]
    assert row["true_positives"] == 2 and row["false_positives"] == 1
    assert row["false_negatives"] == 0 and row["true_negatives"] == 2
    totals = table[["true_positives", "false_positives",
                    "false_negatives", "true_negatives"]].sum(axis=1)
    assert (totals == len(y)).all()
    # Raising the threshold never increases false alarms.
    assert table["false_positives"].is_monotonic_decreasing


def test_undefined_metrics_are_explained():
    y = np.array([0, 0, 1, 1])
    pred = np.array([0, 0, 0, 0])
    res = evaluate(y, pred, model_label="m", split_name="test",
                   dataset_name="d", is_synthetic=False)
    assert any("never predicted" in n for n in res.notes)


def test_single_class_split_skips_auc_with_a_note():
    y = np.zeros(10, dtype=int)
    res = evaluate(y, y, y_score=np.linspace(0, 1, 10), model_label="m",
                   split_name="test", dataset_name="d", is_synthetic=False)
    assert "roc_auc" not in res.headline
    assert any("undefined" in n for n in res.notes)


def test_multiclass_metrics_are_macro_and_labelled():
    y = np.array([0, 1, 2, 2, 1, 0])
    pred = np.array([0, 1, 2, 1, 1, 0])
    names = {0: "benign", 1: "dos", 2: "scan"}
    res = evaluate(y, pred, model_label="m", split_name="test",
                   dataset_name="d", is_synthetic=False, class_names=names)
    assert res.roc_curve is None and "roc_auc" not in res.headline
    assert any("macro" in n for n in res.notes)
    assert res.confusion.shape == (3, 3)


def test_calibration_check_requires_enough_data():
    assert calibration_check([0, 1] * 10, [0.5] * 20, split_name="v") is None


def test_calibration_check_brier_and_reliability():
    rng = np.random.default_rng(0)
    score = rng.random(2000)
    y = (rng.random(2000) < score).astype(int)  # well calibrated by design
    check = calibration_check(y, score, split_name="validation")
    assert check is not None
    assert check.brier < check.brier_reference
    assert check.table["rows"].sum() == 2000
    assert (abs(check.table["mean_score"] - check.table["observed_rate"]) < 0.1).all()
    assert any("not calibrated" in n for n in check.notes)


def test_comparison_table_carries_synthetic_flag(clean_frame):
    split = split_dataset(clean_frame, random_state=1)
    model = train_model(split, TrainingConfig(n_estimators=10),
                        dataset_name="demo", is_synthetic=True)
    table = comparison_table([evaluate_model(model, split.X_test, split.y_test,
                                             split_name="test")])
    assert bool(table["dataset_is_synthetic"].iloc[0]) is True
