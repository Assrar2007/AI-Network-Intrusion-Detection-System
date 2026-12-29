"""Read-only data-quality and familiarity diagnostics.

Nothing here alters a dataset. Each function reports what it found so the
user can decide what to do:

* duplicate / near-duplicate rows and rows whose features collide but whose
  labels disagree,
* feature vectors shared between the training and test splits (a direct
  leakage check),
* per-feature ranges learned from the training split, and a check of one
  hand-entered row against them.

The range check is a simple, explainable rule: "this value lies outside what
the model saw during training". It is NOT drift detection (nothing is
monitored over time) and it is NOT an anomaly or attack detector.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------
# Dataset identity
# --------------------------------------------------------------------------

def frame_fingerprint(frame: pd.DataFrame) -> str:
    """Stable content hash of a table (column names, dtypes and values).

    Used for provenance only: two runs reporting the same fingerprint were fed
    byte-identical cleaned data.
    """
    hasher = hashlib.sha256()
    hasher.update("|".join(map(str, frame.columns)).encode("utf-8"))
    hasher.update("|".join(map(str, frame.dtypes)).encode("utf-8"))
    hashed = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    hasher.update(hashed.tobytes())
    return hasher.hexdigest()[:16]


# --------------------------------------------------------------------------
# Duplicates
# --------------------------------------------------------------------------

@dataclass
class DuplicateReport:
    n_rows: int
    exact_feature_duplicates: int = 0
    conflicting_label_groups: int = 0
    conflicting_label_rows: int = 0
    near_duplicate_rows: int = 0
    near_duplicate_digits: int = 3
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "rows": self.n_rows,
            "exact_feature_duplicates": self.exact_feature_duplicates,
            "conflicting_label_groups": self.conflicting_label_groups,
            "conflicting_label_rows": self.conflicting_label_rows,
            "near_duplicate_rows": self.near_duplicate_rows,
            "near_duplicate_significant_digits": self.near_duplicate_digits,
        }


def _round_significant(values: pd.Series, digits: int) -> pd.Series:
    arr = values.to_numpy(dtype="float64", na_value=np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        magnitude = np.where(arr == 0, 0, np.floor(np.log10(np.abs(arr))))
        factor = 10.0 ** (digits - 1 - magnitude)
        rounded = np.round(arr * factor) / factor
    rounded = np.where(np.isfinite(arr), rounded, arr)
    return pd.Series(rounded, index=values.index)


def duplicate_report(
    frame: pd.DataFrame,
    *,
    label_column: str = "label",
    near_digits: int = 3,
) -> DuplicateReport:
    """Count duplicate structure without changing `frame`.

    *Near-duplicates* are rows that become identical (features only) once
    every numeric feature is rounded to `near_digits` significant digits. They
    are a hint that a split may place almost-identical flows on both sides; the
    count depends on the rounding chosen and is a diagnostic, not a rule.
    """
    features = [c for c in frame.columns if c != label_column]
    rep = DuplicateReport(n_rows=len(frame), near_duplicate_digits=near_digits)
    if not features or frame.empty:
        return rep

    X = frame[features]
    rep.exact_feature_duplicates = int(X.duplicated().sum())

    if label_column in frame.columns:
        keyed = X.astype(str).agg("\x1f".join, axis=1)
        per_key = frame.groupby(keyed, sort=False)[label_column].nunique()
        conflicting = per_key[per_key > 1]
        rep.conflicting_label_groups = int(len(conflicting))
        rep.conflicting_label_rows = int(keyed.isin(conflicting.index).sum())
        if rep.conflicting_label_groups:
            rep.notes.append(
                f"{rep.conflicting_label_rows:,} rows share identical feature "
                "values but carry different labels. No model can separate "
                "them; this often points to a labelling problem."
            )

    rounded = X.copy()
    for col in features:
        if pd.api.types.is_numeric_dtype(rounded[col]):
            rounded[col] = _round_significant(rounded[col], near_digits)
    near = int(rounded.duplicated().sum()) - rep.exact_feature_duplicates
    rep.near_duplicate_rows = max(near, 0)
    return rep


def cross_split_overlap(X_train: pd.DataFrame, X_other: pd.DataFrame) -> int:
    """Rows of `X_other` whose full feature vector also appears in training.

    A non-zero count means the evaluation split contains flows the model has
    effectively already seen, which inflates scores.
    """
    if X_train.empty or X_other.empty:
        return 0
    cols = list(X_train.columns)
    train_keys = set(pd.util.hash_pandas_object(X_train[cols], index=False))
    other_keys = pd.util.hash_pandas_object(X_other[cols], index=False)
    return int(other_keys.isin(train_keys).sum())


# --------------------------------------------------------------------------
# Feature ranges and the "outside familiar data" notice
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class FeatureRange:
    name: str
    kind: str  # "numeric" | "categorical"
    minimum: float | None = None
    maximum: float | None = None
    p01: float | None = None
    p99: float | None = None
    median: float | None = None
    categories: tuple[str, ...] = ()


def feature_ranges(
    X_train: pd.DataFrame, categorical: list[str] | tuple[str, ...] = ()
) -> dict[str, FeatureRange]:
    """Summaries of each feature, learned from the training split only."""
    out: dict[str, FeatureRange] = {}
    cats = set(categorical)
    for col in X_train.columns:
        series = X_train[col]
        if col in cats or not pd.api.types.is_numeric_dtype(series):
            values = tuple(sorted(series.dropna().astype(str).unique()))
            out[col] = FeatureRange(col, "categorical", categories=values)
            continue
        finite = pd.to_numeric(series, errors="coerce").dropna()
        if finite.empty:
            out[col] = FeatureRange(col, "numeric")
            continue
        q = finite.quantile([0.01, 0.5, 0.99])
        out[col] = FeatureRange(
            col, "numeric",
            minimum=float(finite.min()), maximum=float(finite.max()),
            p01=float(q.loc[0.01]), median=float(q.loc[0.5]),
            p99=float(q.loc[0.99]),
        )
    return out


@dataclass(frozen=True)
class RangeFinding:
    feature: str
    value: object
    level: str  # "outside_training_range" | "tail" | "unseen_category" | "missing"
    detail: str


def check_row_against_ranges(
    row: dict, ranges: dict[str, FeatureRange]
) -> list[RangeFinding]:
    """Compare one input row with the training-split feature ranges.

    Levels, from strongest to weakest:

    * ``outside_training_range`` - below the training minimum or above the
      training maximum. Tree models extrapolate as a flat line and linear
      models extrapolate linearly; either way the model has no data here.
    * ``unseen_category`` - a categorical value absent from training.
    * ``tail`` - inside the observed range but outside the 1st-99th
      percentile, i.e. in sparsely populated territory.
    * ``missing`` - left blank; the pipeline will impute it.
    """
    findings: list[RangeFinding] = []
    for name, rng in ranges.items():
        value = row.get(name)
        if value is None or (isinstance(value, float) and np.isnan(value)) or (
            isinstance(value, str) and not value.strip()
        ):
            findings.append(RangeFinding(name, value, "missing",
                                         "No value given; it will be imputed."))
            continue
        if rng.kind == "categorical":
            if rng.categories and str(value) not in rng.categories:
                findings.append(RangeFinding(
                    name, value, "unseen_category",
                    "This category never appeared in the training split."))
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            findings.append(RangeFinding(name, value, "missing",
                                         "Not a number; it will be imputed."))
            continue
        if rng.minimum is None:
            continue
        if number < rng.minimum or number > rng.maximum:
            findings.append(RangeFinding(
                name, number, "outside_training_range",
                f"Outside the training range [{rng.minimum:g}, {rng.maximum:g}]."))
        elif number < rng.p01 or number > rng.p99:
            findings.append(RangeFinding(
                name, number, "tail",
                f"Outside the 1st-99th percentile [{rng.p01:g}, {rng.p99:g}] "
                "of the training split."))
    return findings


def familiarity_verdict(findings: list[RangeFinding]) -> str:
    """Summarise findings as 'familiar', 'unusual' or 'outside'."""
    levels = {f.level for f in findings}
    if levels & {"outside_training_range", "unseen_category"}:
        return "outside"
    if "tail" in levels:
        return "unusual"
    return "familiar"
