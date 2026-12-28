import numpy as np
import pandas as pd
import pytest

from nids import validation as v
from nids.schema import CICFLOW_SCHEMA, GENERIC_SCHEMA


def make_frame(n=300, label_values=None):
    rng = np.random.default_rng(0)
    labels = label_values or (["BENIGN"] * (n - 100) + ["DDoS"] * 100)
    return pd.DataFrame({
        "Flow Duration": rng.integers(1, 10_000, n),
        "Destination Port": rng.integers(1, 65535, n),
        "Total Fwd Packets": rng.integers(1, 200, n),
        "Total Backward Packets": rng.integers(1, 200, n),
        "Label": labels,
    })


def test_valid_frame_passes_and_maps_labels():
    clean, report = v.validate_dataframe(make_frame(), CICFLOW_SCHEMA)
    assert report.ok and clean is not None
    assert set(clean["label"].unique()) == {0, 1}
    assert report.class_counts == {"benign": 200, "attack": 100}
    assert "label" in clean.columns and report.n_features == 4


def test_missing_required_column_is_an_error():
    frame = make_frame().drop(columns=["Total Backward Packets"])
    clean, report = v.validate_dataframe(frame, CICFLOW_SCHEMA)
    assert clean is None
    assert any(i.code == "missing_required_columns" for i in report.errors)


def test_missing_label_column_is_an_error():
    frame = make_frame().rename(columns={"Label": "outcome"})
    clean, report = v.validate_dataframe(frame, CICFLOW_SCHEMA)
    assert clean is None
    assert any(i.code == "missing_label" for i in report.errors)


def test_custom_label_column_is_honoured():
    frame = make_frame().rename(columns={"Label": "Attack Category"})
    clean, report = v.validate_dataframe(
        frame, CICFLOW_SCHEMA, label_column="Attack Category")
    assert report.ok and clean is not None
    assert report.label_column == "attack_category"


def test_single_class_is_rejected():
    frame = make_frame(300, label_values=["BENIGN"] * 300)
    clean, report = v.validate_dataframe(frame, CICFLOW_SCHEMA)
    assert clean is None
    assert any(i.code == "single_class" for i in report.errors)


def test_tiny_class_is_rejected():
    frame = make_frame(300, label_values=["BENIGN"] * 297 + ["DDoS"] * 3)
    clean, report = v.validate_dataframe(frame, CICFLOW_SCHEMA)
    assert clean is None
    assert any(i.code == "class_too_small" for i in report.errors)


def test_empty_frame_is_rejected():
    clean, report = v.validate_dataframe(
        pd.DataFrame(columns=["a", "label"]), GENERIC_SCHEMA)
    assert clean is None
    assert any(i.code == "empty_file" for i in report.errors)


def test_duplicates_are_removed_and_counted():
    frame = make_frame(200)
    doubled = pd.concat([frame, frame], ignore_index=True)
    clean, report = v.validate_dataframe(doubled, CICFLOW_SCHEMA)
    assert report.ok
    assert report.n_duplicates_removed >= 200
    assert len(clean) == len(clean.drop_duplicates())


def test_duplicates_can_be_kept():
    frame = make_frame(200)
    doubled = pd.concat([frame, frame], ignore_index=True)
    clean, report = v.validate_dataframe(
        doubled, CICFLOW_SCHEMA, drop_duplicates=False)
    assert report.n_duplicates_removed == 0
    assert len(clean) == 400


def test_infinity_and_text_become_missing_values():
    frame = make_frame()
    frame = frame.astype({"Flow Duration": object})
    frame.loc[0, "Flow Duration"] = "Infinity"
    frame.loc[1, "Flow Duration"] = "not-a-number"
    clean, report = v.validate_dataframe(frame, CICFLOW_SCHEMA)
    assert report.ok
    assert report.n_nonfinite_cells >= 2
    assert clean["flow_duration"].isna().sum() >= 2


def test_rows_with_no_label_are_dropped():
    frame = make_frame()
    frame.loc[0:4, "Label"] = np.nan
    clean, report = v.validate_dataframe(frame, CICFLOW_SCHEMA)
    assert report.ok
    assert report.n_rows_dropped_missing_label == 5


def test_multiclass_mode_keeps_every_label():
    frame = make_frame(
        300, label_values=["BENIGN"] * 100 + ["DDoS"] * 100 + ["PortScan"] * 100)
    clean, report = v.validate_dataframe(
        frame, CICFLOW_SCHEMA, binary_labels=False)
    assert report.ok
    assert set(report.label_mapping) == {"BENIGN", "DDoS", "PortScan"}
    assert clean["label"].nunique() == 3


def test_severe_imbalance_raises_a_warning():
    frame = make_frame(1020, label_values=["BENIGN"] * 1000 + ["DDoS"] * 20)
    clean, report = v.validate_dataframe(frame, CICFLOW_SCHEMA)
    assert report.ok
    assert any(i.code == "severe_imbalance" for i in report.warnings)


def test_too_few_features_is_an_error():
    frame = pd.DataFrame({"only": range(100), "label": [0, 1] * 50})
    clean, report = v.validate_dataframe(frame, GENERIC_SCHEMA)
    assert clean is None
    assert any(i.code == "too_few_features" for i in report.errors)


def test_row_limit_is_enforced(monkeypatch):
    monkeypatch.setattr(v, "MAX_ROWS", 10)
    clean, report = v.validate_dataframe(make_frame(), CICFLOW_SCHEMA)
    assert clean is None
    assert any(i.code == "too_many_rows" for i in report.errors)


def test_file_size_limit():
    assert v.check_file_size(10) is None
    issue = v.check_file_size(v.MAX_FILE_BYTES + 1)
    assert issue is not None and issue.code == "file_too_large"


def test_high_cardinality_categorical_is_dropped():
    n = 300
    frame = pd.DataFrame({
        "num_a": range(n),
        "num_b": range(n),
        "hostname": [f"host-{i}" for i in range(n)],
        "label": ["BENIGN"] * 200 + ["attack"] * 100,
    })
    clean, report = v.validate_dataframe(frame, GENERIC_SCHEMA)
    assert report.ok
    assert "hostname" not in clean.columns
    assert any(i.code == "high_cardinality_dropped" for i in report.warnings)
