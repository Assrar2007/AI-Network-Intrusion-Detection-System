"""Leakage-safe train / validation / test splitting.

The split happens before any preprocessing is fitted. The test split is
produced once and is not touched while model settings are being chosen.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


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

    X = frame.drop(columns=[label_column])
    y = frame[label_column]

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
