import numpy as np
import pandas as pd

from nids.diagnostics import (
    check_row_against_ranges,
    cross_split_overlap,
    duplicate_report,
    familiarity_verdict,
    feature_ranges,
    frame_fingerprint,
)


def test_fingerprint_is_stable_and_content_sensitive(clean_frame):
    assert frame_fingerprint(clean_frame) == frame_fingerprint(clean_frame.copy())
    changed = clean_frame.copy()
    changed.iloc[0, 0] = changed.iloc[0, 0] + 1
    assert frame_fingerprint(changed) != frame_fingerprint(clean_frame)


def test_duplicate_report_counts_without_changing_data():
    frame = pd.DataFrame({
        "a": [1.0, 1.0, 2.0, 3.0001, 3.0002, 9.0],
        "b": [5, 5, 6, 7, 7, 8],
        "label": [0, 1, 0, 1, 1, 0],
    })
    before = frame.copy()
    rep = duplicate_report(frame, near_digits=3)
    pd.testing.assert_frame_equal(frame, before)
    assert rep.exact_feature_duplicates == 1
    assert rep.conflicting_label_groups == 1
    assert rep.conflicting_label_rows == 2
    assert rep.near_duplicate_rows == 1  # 3.0001 ~ 3.0002 at 3 sig. digits
    assert rep.notes


def test_cross_split_overlap_detects_shared_rows():
    train = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    other = pd.DataFrame({"a": [1, 9], "b": [4, 9]}, index=[10, 11])
    assert cross_split_overlap(train, other) == 1
    assert cross_split_overlap(train, other.iloc[0:0]) == 0


def test_ranges_come_from_training_frame_only():
    train = pd.DataFrame({"x": np.arange(100.0), "proto": ["tcp", "udp"] * 50})
    ranges = feature_ranges(train, ["proto"])
    assert ranges["x"].minimum == 0 and ranges["x"].maximum == 99
    assert ranges["proto"].categories == ("tcp", "udp")


def test_range_check_levels_and_verdict():
    train = pd.DataFrame({"x": np.arange(1000.0), "proto": ["tcp", "udp"] * 500})
    ranges = feature_ranges(train, ["proto"])
    assert familiarity_verdict(
        check_row_against_ranges({"x": 500.0, "proto": "tcp"}, ranges)) == "familiar"
    tail = check_row_against_ranges({"x": 2.0, "proto": "tcp"}, ranges)
    assert [f.level for f in tail] == ["tail"]
    assert familiarity_verdict(tail) == "unusual"
    out = check_row_against_ranges({"x": 5000.0, "proto": "icmp"}, ranges)
    assert {f.level for f in out} == {"outside_training_range", "unseen_category"}
    assert familiarity_verdict(out) == "outside"
    missing = check_row_against_ranges({"x": None, "proto": "tcp"}, ranges)
    assert missing[0].level == "missing"
    assert familiarity_verdict(missing) == "familiar"
