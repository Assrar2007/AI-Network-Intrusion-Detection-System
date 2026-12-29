"""Leakage-safe train / validation / test splitting.

The split happens before any preprocessing is fitted. The test split is
produced once and is not touched while model settings are being chosen.

Three strategies are offered:

* ``random`` - shuffled, stratified by class when every class is large
  enough. Appropriate only when rows are independent.
* ``group`` - every row sharing a value of a metadata column (for example a
  source IP) lands in the same split, so the model is tested on hosts or
  sessions it never saw. Uses an identifier column present in the file; no
  grouping is ever inferred.
* ``time`` - rows are ordered by a timestamp column and the latest rows form
  the test split, mimicking "train on the past, test on the future".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

SPLIT_STRATEGIES = ("random", "group", "time")


@dataclass(frozen=True)
class SplitData:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    stratified: bool
    feature_names: tuple[str, ...]
    strategy: str = "random"
    split_column: str = ""
    notes: tuple[str, ...] = ()

    @property
    def sizes(self) -> dict[str, int]:
        return {
            "train": len(self.X_train),
            "validation": len(self.X_val),
            "test": len(self.X_test),
        }

    def describe(self) -> str:
        s = self.sizes
        total = sum(s.values())
        if self.strategy == "group":
            kind = f"by group ({self.split_column})"
        elif self.strategy == "time":
            kind = f"by time ({self.split_column}, latest rows held out)"
        else:
            kind = "stratified" if self.stratified else "random (not stratified)"
        return (
            f"{total:,} rows split {kind}: "
            f"train {s['train']:,} / validation {s['validation']:,} / "
            f"test {s['test']:,}"
        )


def _can_stratify(y: pd.Series, n_parts: int) -> bool:
    counts = y.value_counts()
    return bool(len(counts) > 1 and counts.min() >= n_parts)


def split_dataset(
    frame: pd.DataFrame,
    *,
    label_column: str = "label",
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = True,
    strategy: str = "random",
    split_values: pd.Series | None = None,
    split_column: str = "",
) -> SplitData:
    """Split into train / validation / test.

    `val_size` is a fraction of the *non-test* remainder, so the three parts
    are disjoint and reproducible for a given seed.

    Stratification is used only when every class has enough rows to appear in
    each part; otherwise the split falls back to a plain random split and says
    so via `SplitData.stratified`.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size must be strictly between 0 and 1")
    if not 0 <= val_size < 1:
        raise ValueError("val_size must be in [0, 1)")
    if label_column not in frame.columns:
        raise KeyError(f"label column {label_column!r} not in frame")
    if strategy not in SPLIT_STRATEGIES:
        raise ValueError(f"strategy must be one of {SPLIT_STRATEGIES}")

    X = frame.drop(columns=[label_column])
    y = frame[label_column]

    if strategy in ("group", "time"):
        if split_values is None or len(split_values) != len(frame):
            raise ValueError(
                f"A {strategy} split needs a metadata column aligned with the "
                "rows; none was supplied."
            )
        values = pd.Series(np.asarray(split_values), index=frame.index)
        if strategy == "group":
            return _group_split(X, y, values, test_size, val_size,
                                random_state, split_column)
        return _time_split(X, y, values, test_size, val_size, split_column)

    use_strat = stratify and _can_stratify(y, n_parts=3)
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
        stratify=y if use_strat else None,
    )

    if val_size > 0:
        use_strat_val = use_strat and _can_stratify(y_rest, n_parts=2)
        X_train, X_val, y_train, y_val = train_test_split(
            X_rest, y_rest,
            test_size=val_size,
            random_state=random_state,
            shuffle=True,
            stratify=y_rest if use_strat_val else None,
        )
    else:
        X_train, y_train = X_rest, y_rest
        X_val = X_rest.iloc[0:0]
        y_val = y_rest.iloc[0:0]

    return SplitData(
        X_train=X_train, X_val=X_val, X_test=X_test,
        y_train=y_train, y_val=y_val, y_test=y_test,
        stratified=use_strat,
        feature_names=tuple(X.columns),
    )


def _check_classes(y_parts: dict[str, pd.Series], y: pd.Series) -> list[str]:
    notes = []
    classes = set(y.unique())
    for name, part in y_parts.items():
        if len(part) and set(part.unique()) != classes:
            missing = sorted(classes - set(part.unique()))
            notes.append(
                f"The {name} split is missing class(es) {missing}; metrics for "
                "those classes are undefined on it."
            )
    return notes


def _group_split(X, y, groups, test_size, val_size, seed, column) -> SplitData:
    if groups.isna().any():
        raise ValueError(f"Group column {column!r} has missing values.")
    n_groups = groups.nunique()
    if n_groups < 3 or (val_size > 0 and n_groups < 4):
        raise ValueError(
            f"Group column {column!r} has only {n_groups} distinct value(s); "
            "a group split needs at least one group per split."
        )
    outer = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    rest_idx, test_idx = next(outer.split(X, y, groups))
    X_rest, y_rest, g_rest = X.iloc[rest_idx], y.iloc[rest_idx], groups.iloc[rest_idx]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
    if val_size > 0:
        inner = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
        tr, va = next(inner.split(X_rest, y_rest, g_rest))
        X_train, y_train = X_rest.iloc[tr], y_rest.iloc[tr]
        X_val, y_val = X_rest.iloc[va], y_rest.iloc[va]
    else:
        X_train, y_train = X_rest, y_rest
        X_val, y_val = X_rest.iloc[0:0], y_rest.iloc[0:0]
    notes = [
        f"{n_groups:,} distinct {column} values; no value appears in more than "
        "one split. Split sizes follow group sizes, so they only approximate "
        "the requested shares."
    ]
    notes += _check_classes({"train": y_train, "validation": y_val,
                             "test": y_test}, y)
    return SplitData(X_train, X_val, X_test, y_train, y_val, y_test,
                     stratified=False, feature_names=tuple(X.columns),
                     strategy="group", split_column=column, notes=tuple(notes))


def _time_split(X, y, stamps, test_size, val_size, column) -> SplitData:
    if pd.api.types.is_numeric_dtype(stamps):
        order_key = pd.to_numeric(stamps, errors="coerce")
    else:
        order_key = pd.to_datetime(stamps, errors="coerce", format="mixed")
    n_bad = int(order_key.isna().sum())
    if n_bad:
        raise ValueError(
            f"{n_bad:,} value(s) in {column!r} could not be read as a time; a "
            "time split needs every row to have one."
        )
    order = np.argsort(order_key.to_numpy(), kind="stable")
    n = len(order)
    n_test = max(1, int(round(n * test_size)))
    n_rest = n - n_test
    n_val = int(round(n_rest * val_size)) if val_size > 0 else 0
    tr, va, te = order[: n_rest - n_val], order[n_rest - n_val: n_rest], order[n_rest:]
    X_train, X_val, X_test = X.iloc[tr], X.iloc[va], X.iloc[te]
    y_train, y_val, y_test = y.iloc[tr], y.iloc[va], y.iloc[te]
    notes = [
        "Rows were ordered by time; validation and test are later than every "
        "training row. Ties at the boundaries are broken by file order."
    ]
    notes += _check_classes({"train": y_train, "validation": y_val,
                             "test": y_test}, y)
    return SplitData(X_train, X_val, X_test, y_train, y_val, y_test,
                     stratified=False, feature_names=tuple(X.columns),
                     strategy="time", split_column=column, notes=tuple(notes))


def class_balance(y: pd.Series, names: dict[int, str] | None = None) -> pd.DataFrame:
    counts = y.value_counts().sort_index()
    labels = [
        (names or {}).get(int(k), str(k)) for k in counts.index
    ]
    return pd.DataFrame({
        "class": labels,
        "count": counts.to_numpy(),
        "share": np.round(counts.to_numpy() / max(len(y), 1), 4),
    })
