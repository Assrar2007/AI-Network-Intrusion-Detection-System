import numpy as np
import pandas as pd
import pytest
from dataclasses import replace

from nids.splitting import split_dataset
from nids.training import (
    MODEL_CHOICES,
    TrainingConfig,
    build_estimator,
    train_baselines,
    train_model,
)


@pytest.fixture
def split(clean_frame):
    return split_dataset(clean_frame, random_state=3)


def test_fingerprint_changes_with_any_setting():
    base = TrainingConfig()
    assert base.fingerprint() == TrainingConfig().fingerprint()
    assert base.fingerprint() != replace(base, n_estimators=10).fingerprint()
    assert base.fingerprint() != replace(base, random_state=1).fingerprint()
    assert base.fingerprint() != replace(base, test_size=0.3).fingerprint()


def test_unknown_model_key_is_rejected():
    with pytest.raises(KeyError):
        build_estimator(TrainingConfig(model_key="magic"))


@pytest.mark.parametrize("key", [k for k in MODEL_CHOICES])
def test_every_offered_model_trains_and_predicts(split, key):
    model = train_model(split, TrainingConfig(model_key=key, n_estimators=20))
    predictions = model.predict(split.X_test)
    assert len(predictions) == len(split.X_test)
    assert set(np.unique(predictions)) <= {0, 1}


def test_training_is_reproducible(split):
    config = TrainingConfig(n_estimators=30)
    a = train_model(split, config).predict(split.X_test)
    b = train_model(split, config).predict(split.X_test)
    assert np.array_equal(a, b)


def test_model_records_its_provenance(split):
    model = train_model(split, TrainingConfig(n_estimators=20),
                        dataset_name="demo.csv", is_synthetic=True)
    assert model.dataset_name == "demo.csv"
    assert model.is_synthetic is True
    assert model.split_sizes == split.sizes
    assert model.fingerprint == model.config.fingerprint()


def test_feature_order_is_preserved_and_shuffling_does_not_change_output(split):
    model = train_model(split, TrainingConfig(n_estimators=20))
    assert model.feature_names == split.feature_names
    shuffled = split.X_test[list(reversed(split.feature_names))]
    assert np.array_equal(model.predict(split.X_test), model.predict(shuffled))


def test_predicting_without_a_training_feature_raises(split):
    model = train_model(split, TrainingConfig(n_estimators=20))
    with pytest.raises(ValueError, match="missing feature column"):
        model.predict(split.X_test.drop(columns=[split.feature_names[0]]))


def test_extra_columns_at_prediction_time_are_ignored(split):
    model = train_model(split, TrainingConfig(n_estimators=20))
    extra = split.X_test.copy()
    extra["unseen_column"] = 1.0
    assert np.array_equal(model.predict(extra), model.predict(split.X_test))


def test_feature_importances_are_returned_for_trees(split):
    model = train_model(split, TrainingConfig(n_estimators=20))
    importances = model.feature_importances()
    assert importances is not None
    assert list(importances.columns) == ["feature", "importance"]
    assert importances["importance"].is_monotonic_decreasing


def test_baselines_fit_and_are_labelled(split):
    baselines = train_baselines(split, TrainingConfig())
    assert set(baselines) == {"majority_baseline", "stratified_baseline"}
    majority = baselines["majority_baseline"]
    predictions = majority.predict(split.X_test)
    assert len(set(predictions.tolist())) == 1


def test_a_trained_model_beats_the_majority_baseline(split):
    model = train_model(split, TrainingConfig(n_estimators=100))
    baseline = train_baselines(split, TrainingConfig())["majority_baseline"]
    from sklearn.metrics import f1_score
    assert f1_score(split.y_test, model.predict(split.X_test)) > f1_score(
        split.y_test, baseline.predict(split.X_test))


def test_categorical_features_are_handled_end_to_end():
    n = 400
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({
        "duration": rng.normal(size=n),
        "src_bytes": rng.normal(size=n),
        "protocol_type": rng.choice(["tcp", "udp", "icmp"], n),
        "label": (rng.random(n) < 0.3).astype(int),
    })
    split = split_dataset(frame)
    model = train_model(split, TrainingConfig(n_estimators=20),
                        categorical=["protocol_type"])
    assert len(model.predict(split.X_test)) == len(split.X_test)


def test_trained_model_records_provenance_and_training_ranges(clean_frame):
    from nids.splitting import split_dataset as _split
    split = _split(clean_frame, random_state=4)
    model = train_model(split, TrainingConfig(n_estimators=5,
                                              dataset_fingerprint="abc"),
                        raw_label_mapping={"BENIGN": 0, "X": 1})
    assert model.dataset_fingerprint == "abc"
    assert model.split_strategy == "random"
    assert model.n_rows_used == len(clean_frame)
    feat = split.feature_names[0]
    assert model.feature_ranges[feat].maximum == split.X_train[feat].max()
    assert model.positive_scores(split.X_test).shape == (len(split.X_test),)


def test_positive_scores_absent_for_multiclass(clean_frame):
    from nids.splitting import split_dataset as _split
    frame = clean_frame.copy()
    frame.loc[frame.index[:100], "label"] = 2
    split = _split(frame)
    model = train_model(split, TrainingConfig(n_estimators=5),
                        class_names={0: "a", 1: "b", 2: "c"})
    assert model.positive_class is None
    assert model.positive_scores(split.X_test) is None
