import pytest

from nids import schema


def test_normalise_name_collapses_punctuation_and_case():
    assert schema.normalise_name(" Flow  Duration ") == "flow_duration"
    assert schema.normalise_name("Total_Fwd-Packets") == "total_fwd_packets"
    assert schema.normalise_name("Fwd Packets/s") == "fwd_packets_s"


def test_detect_schema_matches_cic_columns_despite_formatting():
    columns = [" Destination Port", "Flow Duration", "Total Fwd Packets",
               " Total Backward Packets", "Label"]
    assert schema.detect_schema(columns).key == "cicflow"


def test_detect_schema_matches_nslkdd():
    assert schema.detect_schema(schema.NSLKDD_HEADER).key == "nslkdd"


def test_detect_schema_falls_back_to_generic():
    assert schema.detect_schema(["a", "b", "label"]).key == "generic"


def test_nslkdd_header_has_41_features_plus_label_and_difficulty():
    assert len(schema.NSLKDD_HEADER) == 43
    assert schema.NSLKDD_HEADER[-2:] == ("label", "difficulty")


@pytest.mark.parametrize("value,expected", [
    ("BENIGN", True), ("benign", True), ("Normal", True), ("0", True),
    ("DDoS", False), ("neptune", False), ("1", False),
])
def test_is_benign_mapping(value, expected):
    assert schema.is_benign(value, schema.CICFLOW_SCHEMA) is expected


def test_get_schema_rejects_unknown_key():
    with pytest.raises(KeyError):
        schema.get_schema("nope")
