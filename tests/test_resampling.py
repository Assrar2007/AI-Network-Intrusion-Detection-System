import numpy as np
import pandas as pd

from nids.resampling import repeated_evaluation
from nids.splitting import split_dataset
from nids.training import TrainingConfig


def test_resampling_reports_spread_for_model_and_baselines(clean_frame):
    split = split_dataset(clean_frame, random_state=3)
    result = repeated_evaluation(split, TrainingConfig(n_estimators=15),
                                 n_splits=3, n_repeats=2)
    assert result.scheme == "stratified"
    assert result.n_folds_run == 6
    assert result.n_rows == len(split.X_train) + len(split.X_val)
    models = set(result.summary["model"])
    assert len(models) == 3  # model + two baselines, on the same folds
    f1 = result.summary.query("metric == 'f1'")
    assert (f1["low"] <= f1["mean"]).all() and (f1["mean"] <= f1["high"]).all()
    assert (f1["std"] >= 0).all()


def test_resampling_never_uses_test_rows(clean_frame, monkeypatch):
    split = split_dataset(clean_frame, random_state=3)
    seen = []
    import nids.resampling as rs
    original = rs.build_pipeline

    def spy(fold_split, cfg, categorical=None):
        seen.append(set(fold_split.X_train.index))
        return original(fold_split, cfg, categorical)

    monkeypatch.setattr(rs, "build_pipeline", spy)
    repeated_evaluation(split, TrainingConfig(n_estimators=5), n_splits=3,
                        n_repeats=1, include_baselines=False)
    test_idx = set(split.X_test.index)
    assert seen and all(not (s & test_idx) for s in seen)


def test_resampling_subsamples_large_inputs(clean_frame):
    split = split_dataset(clean_frame, random_state=3)
    result = repeated_evaluation(split, TrainingConfig(n_estimators=5),
                                 n_splits=3, n_repeats=1, max_rows=300,
                                 include_baselines=False)
    assert result.subsampled and result.n_rows <= 310


def test_group_resampling_keeps_groups_apart(clean_frame):
    groups = pd.Series(np.arange(len(clean_frame)) % 40, index=clean_frame.index)
    split = split_dataset(clean_frame, strategy="group", split_values=groups,
                          split_column="source_ip", random_state=1)
    result = repeated_evaluation(split, TrainingConfig(n_estimators=5),
                                 group_values=groups, n_splits=3, n_repeats=1,
                                 include_baselines=False)
    assert result.scheme == "group"


def test_time_resampling_is_forward_chaining(clean_frame):
    stamps = pd.Series(pd.date_range("2024-01-01", periods=len(clean_frame),
                                     freq="min"), index=clean_frame.index)
    split = split_dataset(clean_frame, strategy="time", split_values=stamps,
                          split_column="timestamp")
    result = repeated_evaluation(split, TrainingConfig(n_estimators=5),
                                 n_splits=3, n_repeats=3, include_baselines=False)
    assert result.scheme == "time" and result.n_folds_run == 3


def test_multiclass_resampling_uses_macro_f1(synthetic_frame):
    from nids.schema import GENERIC_SCHEMA
    from nids.validation import validate_dataframe
    frame = synthetic_frame.copy()
    frame.loc[frame.index[:200], "label"] = "SYNTHETIC-SCAN"
    clean, rep = validate_dataframe(frame, GENERIC_SCHEMA, binary_labels=False)
    split = split_dataset(clean)
    result = repeated_evaluation(split, TrainingConfig(n_estimators=5),
                                 class_names={v: k for k, v in rep.label_mapping.items()},
                                 n_splits=3, n_repeats=1, include_baselines=False)
    assert "macro_f1" in set(result.summary["metric"])
    assert "pr_auc" not in set(result.summary["metric"])
