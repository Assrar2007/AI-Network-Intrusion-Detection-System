import numpy as np
import pandas as pd
import pytest

from nids.data import (
    SYNTHETIC_FEATURES,
    generate_synthetic,
    load_synthetic,
    load_upload,
    nslkdd_header,
    read_csv_bytes,
)


def test_synthetic_shape_and_columns():
    frame = generate_synthetic(1000, random_state=0)
    assert len(frame) == 1000
    assert list(frame.columns) == list(SYNTHETIC_FEATURES) + ["label"]


def test_synthetic_is_reproducible():
    a = generate_synthetic(500, random_state=4)
    b = generate_synthetic(500, random_state=4)
    pd.testing.assert_frame_equal(a, b)


def test_synthetic_respects_the_attack_share():
    frame = generate_synthetic(2000, attack_fraction=0.1, random_state=1)
    share = (frame["label"] != "BENIGN").mean()
    assert share == pytest.approx(0.1, abs=0.005)


def test_synthetic_labels_are_explicitly_marked():
    frame = generate_synthetic(200, random_state=1)
    assert set(frame["label"].unique()) == {"BENIGN", "SYNTHETIC-ATTACK"}


def test_synthetic_values_stay_physically_plausible():
    frame = generate_synthetic(2000, random_state=2)
    assert frame["destination_port"].between(1, 65535).all()
    assert (frame["total_fwd_packets"] >= 0).all()
    assert (frame["flow_duration"] >= 0).all()
    assert np.isfinite(frame.drop(columns=["label"]).to_numpy()).all()


def test_higher_difficulty_makes_the_classes_overlap_more():
    from nids.schema import GENERIC_SCHEMA
    from nids.splitting import split_dataset
    from nids.training import TrainingConfig, train_model
    from nids.validation import validate_dataframe
    from sklearn.metrics import f1_score

    scores = []
    for difficulty in (0.0, 6.0):
        frame = generate_synthetic(3000, difficulty=difficulty, random_state=3)
        clean, _ = validate_dataframe(frame, GENERIC_SCHEMA)
        split = split_dataset(clean, random_state=3)
        model = train_model(split, TrainingConfig(n_estimators=60))
        scores.append(f1_score(split.y_test, model.predict(split.X_test)))
    assert scores[0] > scores[1]


@pytest.mark.parametrize("kwargs", [
    {"attack_fraction": 0.0}, {"attack_fraction": 1.0}, {"n_samples": 10},
])
def test_invalid_synthetic_parameters_are_rejected(kwargs):
    with pytest.raises(ValueError):
        generate_synthetic(**kwargs)


def test_load_synthetic_is_flagged_as_synthetic():
    loaded = load_synthetic(n_samples=200)
    assert loaded.is_synthetic is True
    assert "Synthetic" in loaded.source_name


def test_read_csv_bytes_parses_in_memory():
    raw = b"a,b,Label\n1,2,BENIGN\n3,4,DDoS\n"
    frame = read_csv_bytes(raw, source_name="x.csv")
    assert list(frame.columns) == ["a", "b", "Label"]
    assert len(frame) == 2


def test_load_upload_detects_the_cic_schema():
    raw = (b"Destination Port,Flow Duration,Total Fwd Packets,"
           b"Total Backward Packets,Label\n80,10,1,1,BENIGN\n")
    loaded = load_upload(raw, source_name="flows.csv")
    assert loaded.schema.key == "cicflow"
    assert loaded.is_synthetic is False


def test_headerless_nslkdd_gets_its_documented_header():
    row = ",".join(["0", "tcp", "http", "SF"] + ["0"] * 37 + ["normal", "20"])
    loaded = load_upload(row.encode(), source_name="KDDTest.txt",
                         schema_key="nslkdd", headerless_nslkdd=True)
    assert list(loaded.frame.columns) == nslkdd_header()
    assert loaded.frame.loc[0, "protocol_type"] == "tcp"
