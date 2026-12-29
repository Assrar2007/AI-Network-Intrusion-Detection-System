"""Charts are checked by rendering them to Vega-Lite specs."""

import pandas as pd
import pytest

from nids import charts
from nids.evaluation import evaluate_model, threshold_table, comparison_table
from nids.splitting import class_balance, split_dataset
from nids.training import TrainingConfig, train_model


@pytest.fixture(scope="module")
def artefacts():
    from nids.data import generate_synthetic
    from nids.schema import GENERIC_SCHEMA
    from nids.validation import validate_dataframe

    clean, _ = validate_dataframe(generate_synthetic(800, random_state=6),
                                  GENERIC_SCHEMA)
    split = split_dataset(clean, random_state=6)
    model = train_model(split, TrainingConfig(n_estimators=25),
                        dataset_name="demo", is_synthetic=True)
    result = evaluate_model(model, split.X_test, split.y_test,
                            split_name="test")
    return clean, split, model, result


def test_class_balance_chart_renders(artefacts):
    clean, *_ = artefacts
    spec = charts.class_balance_chart(
        class_balance(clean["label"], {0: "benign", 1: "attack"})).to_dict()
    assert spec["mark"]["type"] == "bar"
    assert spec["title"] == "Class balance"


def test_distribution_and_box_charts_render(artefacts):
    clean, *_ = artefacts
    frame = clean.assign(label_name=clean["label"].map({0: "benign", 1: "attack"}))
    assert charts.feature_distribution_chart(frame, "flow_duration").to_dict()
    assert charts.box_by_class_chart(frame, "flow_duration").to_dict()


def test_correlation_chart_renders(artefacts):
    clean, *_ = artefacts
    columns = [c for c in clean.columns if c != "label"][:4]
    spec = charts.correlation_chart(clean, columns).to_dict()
    assert spec["mark"]["type"] == "rect"


def test_confusion_chart_is_layered_with_counts(artefacts):
    *_, result = artefacts
    spec = charts.confusion_chart(result.confusion, "cm").to_dict()
    assert len(spec["layer"]) == 2


def test_roc_and_pr_charts_render(artefacts):
    *_, result = artefacts
    assert charts.roc_chart(result.roc_curve, result.headline["roc_auc"]).to_dict()
    assert charts.pr_chart(result.pr_curve, result.headline["pr_auc"],
                           result.positive_rate).to_dict()


def test_importance_chart_limits_the_number_of_bars(artefacts):
    *_, model, _ = artefacts
    frame = model.feature_importances()
    spec = charts.importance_chart(frame, top_n=3).to_dict()
    assert len(spec["datasets"][spec["data"]["name"]]) == 3


def test_threshold_and_comparison_charts_render(artefacts):
    _, split, model, result = artefacts
    table = threshold_table(split.y_test, model.predict_proba(split.X_test)[:, 1])
    assert charts.threshold_chart(table).to_dict()
    assert charts.comparison_chart(comparison_table([result])).to_dict()


def test_confusion_chart_keeps_the_class_order_of_the_matrix(artefacts):
    *_, result = artefacts
    spec = charts.confusion_chart(result.confusion, "cm").to_dict()
    order = list(result.confusion.index)
    assert order == ["benign", "attack"]
    for layer in spec["layer"]:
        for axis in ("x", "y"):
            if "sort" in layer["encoding"][axis]:
                assert layer["encoding"][axis]["sort"] == order


def test_reliability_chart_builds():
    from nids.charts import reliability_chart
    table = pd.DataFrame({"mean_score": [0.1, 0.5, 0.9],
                          "observed_rate": [0.12, 0.4, 0.95], "rows": [10, 10, 10]})
    assert reliability_chart(table).to_dict()


def test_confusion_chart_scales_for_many_classes():
    import numpy as np
    from nids.charts import confusion_chart
    names = [f"class_{i}" for i in range(15)]
    matrix = pd.DataFrame(np.eye(15, dtype=int), index=pd.Index(names, name="actual"),
                          columns=pd.Index(names, name="predicted"))
    spec = confusion_chart(matrix, "many").to_dict()
    assert spec["height"] == {"step": 26}
