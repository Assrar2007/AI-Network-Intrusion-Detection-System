import numpy as np
import pandas as pd
import pytest

from nids.splitting import class_balance, split_dataset


def frame(n=500, minority=0.2):
    rng = np.random.default_rng(1)
    labels = (rng.random(n) < minority).astype(int)
    return pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n),
                         "label": labels})


def test_parts_are_disjoint_and_cover_the_data():
    split = split_dataset(frame(), test_size=0.2, val_size=0.25)
    indices = [set(part.index) for part in
               (split.X_train, split.X_val, split.X_test)]
    assert not indices[0] & indices[1]
    assert not indices[0] & indices[2]
    assert not indices[1] & indices[2]
    assert sum(len(i) for i in indices) == 500


def test_split_is_reproducible_for_a_fixed_seed():
    a = split_dataset(frame(), random_state=11)
    b = split_dataset(frame(), random_state=11)
    assert list(a.X_test.index) == list(b.X_test.index)


def test_a_different_seed_gives_a_different_test_split():
    a = split_dataset(frame(), random_state=1)
    b = split_dataset(frame(), random_state=2)
    assert list(a.X_test.index) != list(b.X_test.index)


def test_stratification_preserves_class_proportions():
    data = frame(2000, minority=0.1)
    split = split_dataset(data, stratify=True)
    assert split.stratified
    overall = data["label"].mean()
    for part in (split.y_train, split.y_val, split.y_test):
        assert abs(part.mean() - overall) < 0.02


def test_stratification_is_skipped_when_a_class_is_too_small():
    data = frame(200)
    data.loc[:, "label"] = 0
    data.loc[0:1, "label"] = 1  # two rows only
    split = split_dataset(data, stratify=True)
    assert split.stratified is False


def test_zero_validation_share_leaves_an_empty_validation_part():
    split = split_dataset(frame(), val_size=0.0)
    assert len(split.X_val) == 0
    assert len(split.X_train) + len(split.X_test) == 500


def test_label_is_not_among_the_features():
    split = split_dataset(frame())
    assert "label" not in split.feature_names
    assert split.feature_names == ("a", "b")


@pytest.mark.parametrize("kwargs", [
    {"test_size": 0.0}, {"test_size": 1.0}, {"val_size": 1.0},
])
def test_invalid_fractions_are_rejected(kwargs):
    with pytest.raises(ValueError):
        split_dataset(frame(), **kwargs)


def test_missing_label_column_raises():
    with pytest.raises(KeyError):
        split_dataset(frame(), label_column="target")


def test_class_balance_shares_sum_to_one():
    balance = class_balance(frame()["label"], {0: "benign", 1: "attack"})
    assert set(balance["class"]) == {"benign", "attack"}
    assert abs(balance["share"].sum() - 1.0) < 1e-6


# --- group- and time-aware splits ------------------------------------------



def test_group_split_keeps_every_group_in_one_part(clean_frame):
    groups = pd.Series(np.arange(len(clean_frame)) % 30, index=clean_frame.index)
    split = split_dataset(clean_frame, strategy="group", split_values=groups,
                          split_column="source_ip")
    parts = [set(groups.loc[p.index]) for p in (split.X_train, split.X_val, split.X_test)]
    assert not (parts[0] & parts[1]) and not (parts[0] & parts[2]) and not (parts[1] & parts[2])
    assert split.strategy == "group" and "source_ip" in split.describe()
    assert sum(split.sizes.values()) == len(clean_frame)


def test_group_split_refuses_too_few_groups(clean_frame):
    groups = pd.Series(np.arange(len(clean_frame)) % 2, index=clean_frame.index)
    with pytest.raises(ValueError, match="distinct value"):
        split_dataset(clean_frame, strategy="group", split_values=groups)


def test_time_split_tests_on_the_latest_rows(clean_frame):
    stamps = pd.Series(pd.date_range("2024-01-01", periods=len(clean_frame), freq="s"))
    stamps = stamps.sample(frac=1.0, random_state=0).reset_index(drop=True)
    split = split_dataset(clean_frame, strategy="time", split_values=stamps,
                          split_column="timestamp")
    assert stamps.loc[split.X_train.index].max() < stamps.loc[split.X_val.index].min()
    assert stamps.loc[split.X_val.index].max() < stamps.loc[split.X_test.index].min()


def test_time_split_rejects_unparseable_times(clean_frame):
    stamps = pd.Series(["not a time"] * len(clean_frame))
    with pytest.raises(ValueError, match="could not be read"):
        split_dataset(clean_frame, strategy="time", split_values=stamps)


def test_group_split_needs_metadata(clean_frame):
    with pytest.raises(ValueError, match="metadata"):
        split_dataset(clean_frame, strategy="group")
