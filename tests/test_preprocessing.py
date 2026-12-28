import numpy as np
import pandas as pd
import pytest

from nids.preprocessing import (
    align_to_schema,
    build_preprocessor,
    missing_features,
    split_feature_types,
    unexpected_features,
)


@pytest.fixture
def mixed_frame():
    return pd.DataFrame({
        "duration": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0],
        "bytes": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        "protocol": ["tcp", "udp", "tcp", "tcp", "udp", "tcp"],
    })


def test_split_feature_types_separates_text_columns(mixed_frame):
    numeric, cats = split_feature_types(mixed_frame)
    assert numeric == ["duration", "bytes"]
    assert cats == ["protocol"]


def test_declared_categorical_overrides_numeric_dtype(mixed_frame):
    numeric, cats = split_feature_types(mixed_frame, categorical=["bytes"])
    assert "bytes" in cats and "bytes" not in numeric


def test_imputation_uses_training_statistics_only(mixed_frame):
    train = mixed_frame.iloc[:4]
    test = mixed_frame.iloc[4:].copy()
    test.loc[:, "duration"] = np.nan

    pre = build_preprocessor(train, scale=False)
    pre.fit(train)
    out = pd.DataFrame(pre.transform(test),
                       columns=pre.get_feature_names_out())
    # Median of the training column (1, 2, 4) is 2.0; the test rows' own
    # values must not influence it.
    assert np.allclose(out["duration"], 2.0)


def test_scaling_is_fitted_on_training_data_only():
    train = pd.DataFrame({"x": [0.0, 10.0], "y": [1.0, 1.0]})
    pre = build_preprocessor(train, scale=True)
    pre.fit(train)
    transformed = pre.transform(pd.DataFrame({"x": [5.0], "y": [1.0]}))
    # Train mean is 5, so a test value of 5 maps to exactly 0.
    assert abs(float(transformed[0, 0])) < 1e-9


def test_unseen_categories_do_not_raise(mixed_frame):
    pre = build_preprocessor(mixed_frame, categorical=["protocol"])
    pre.fit(mixed_frame)
    out = pre.transform(pd.DataFrame({
        "duration": [1.0], "bytes": [2.0], "protocol": ["sctp"]}))
    assert out.shape[0] == 1
    assert np.isfinite(out).all()


def test_preprocessor_rejects_an_empty_frame():
    with pytest.raises(ValueError):
        build_preprocessor(pd.DataFrame(index=range(3)))


def test_align_to_schema_fixes_column_order():
    row = {"bytes": 2, "duration": 1}
    aligned = align_to_schema(row, ("duration", "bytes"))
    assert list(aligned.columns) == ["duration", "bytes"]
    assert aligned.iloc[0].tolist() == [1, 2]


def test_align_to_schema_ignores_extra_keys_and_fills_absent_ones():
    aligned = align_to_schema({"duration": 1, "junk": 9}, ("duration", "bytes"))
    assert list(aligned.columns) == ["duration", "bytes"]
    assert pd.isna(aligned.loc[0, "bytes"])


def test_align_to_schema_coerces_text_numbers_using_the_reference():
    reference = pd.DataFrame({"duration": [1.0, 2.0]})
    aligned = align_to_schema({"duration": "3.5"}, ("duration",), reference)
    assert aligned.loc[0, "duration"] == 3.5


def test_missing_and_unexpected_feature_helpers():
    row = {"a": 1, "b": "", "d": 4}
    assert missing_features(row, ["a", "b", "c"]) == ["b", "c"]
    assert unexpected_features(row, ["a", "b", "c"]) == ["d"]
