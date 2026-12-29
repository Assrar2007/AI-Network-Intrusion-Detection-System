"""Repeated resampling on the development rows, to show score variance.

A single train / validation split gives one number whose luck is invisible.
This module refits the chosen model (and the trivial baselines, on the very
same folds) several times and reports the spread.

It uses ONLY the development rows (train + validation). The test split is
never touched here, so repeated resampling does not erode the final test
estimate.

Fold scheme follows the split strategy:

* random  -> repeated stratified k-fold (plain k-fold if a class is too small)
* group   -> stratified group k-fold, repeated with different shuffles
* time    -> forward-chaining folds (train on earlier rows, test on later);
             a single pass, because reshuffling time would leak the future.

The reported interval is the mean plus/minus 1.96 standard errors across
folds. Folds share training rows, so the scores are not independent and the
interval is optimistic. Read it as "how much does this score move", not as a
formal confidence interval.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
)

from .training import BASELINE_MODELS, MODEL_CHOICES, TrainingConfig, build_pipeline
from .splitting import SplitData

#: Rows above this are stratified-subsampled before resampling, to bound
#: compute time on the hosted app. The subsample size is reported.
DEFAULT_MAX_ROWS = 20_000


@dataclass
class ResamplingResult:
    scheme: str
    n_folds_run: int
    n_rows: int
    subsampled: bool
    folds: pd.DataFrame
    summary: pd.DataFrame
    notes: list[str] = field(default_factory=list)


def _fold_metrics(y_true, y_pred, y_score, binary: bool, positive: int) -> dict:
    out = {
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred),
    }
    if binary:
        kw = {"pos_label": positive, "zero_division": 0}
        out["precision"] = precision_score(y_true, y_pred, **kw)
        out["recall"] = recall_score(y_true, y_pred, **kw)
        out["f1"] = f1_score(y_true, y_pred, **kw)
        if y_score is not None and len(np.unique(y_true)) == 2:
            out["pr_auc"] = average_precision_score(y_true == positive, y_score)
    else:
        out["macro_f1"] = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return {k: float(v) for k, v in out.items()}


def _folds(X, y, groups, scheme, n_splits, n_repeats, seed):
    if scheme == "time":
        yield from TimeSeriesSplit(n_splits=n_splits).split(X)
        return
    for rep in range(n_repeats):
        rs = seed + rep
        if scheme == "group":
            cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=rs)
            yield from cv.split(X, y, groups)
        elif scheme == "stratified":
            yield from StratifiedKFold(n_splits, shuffle=True, random_state=rs).split(X, y)
        else:
            yield from KFold(n_splits, shuffle=True, random_state=rs).split(X)


def repeated_evaluation(
    split: SplitData,
    config: TrainingConfig,
    *,
    categorical: list[str] | None = None,
    class_names: dict[int, str] | None = None,
    positive_class: int = 1,
    group_values: pd.Series | None = None,
    n_splits: int = 5,
    n_repeats: int = 2,
    max_rows: int = DEFAULT_MAX_ROWS,
    include_baselines: bool = True,
) -> ResamplingResult:
    """Refit on k folds of the development rows and summarise the spread.

    `group_values` must be indexed like the original cleaned frame (the split
    keeps that index) and is required for group-aware resampling.
    """
    names = class_names or {0: "benign", 1: "attack"}
    binary = len(names) == 2
    X = pd.concat([split.X_train, split.X_val])
    y = pd.concat([split.y_train, split.y_val])
    notes: list[str] = []

    subsampled = False
    if len(X) > max_rows:
        X = X.groupby(y, group_keys=False).sample(
            frac=max_rows / len(X), random_state=config.random_state)
        y = y.loc[X.index]
        subsampled = True
        notes.append(
            f"Development rows were subsampled (stratified) to {len(X):,} to "
            "keep resampling fast."
        )
    if split.strategy == "time":
        # Keep the chronological order the time split established.
        order = pd.concat([split.X_train, split.X_val]).index
        kept = set(X.index)
        X = X.loc[[i for i in order if i in kept]]
        y = y.loc[X.index]

    counts = y.value_counts()
    if split.strategy == "time":
        scheme = "time"
    elif split.strategy == "group":
        scheme = "group"
    elif counts.min() >= n_splits:
        scheme = "stratified"
    else:
        scheme = "plain"
        notes.append("A class has fewer rows than folds, so folds are not "
                     "stratified and some may lack that class.")

    groups = None
    if scheme == "group":
        if group_values is None:
            raise ValueError("Group-aware resampling needs the group column.")
        groups = pd.Series(np.asarray(group_values.loc[X.index]), index=X.index)
        n_groups = groups.nunique()
        if n_groups < n_splits:
            n_splits = max(2, int(n_groups))
            notes.append(f"Only {n_groups} groups: reduced to {n_splits} folds.")
    if counts.min() < 2:
        raise ValueError("A class has fewer than 2 development rows; "
                         "resampling is not possible.")

    models = [config.model_key]
    if include_baselines:
        models += [k for k in BASELINE_MODELS if k != config.model_key]

    rows = []
    for fold_id, (tr, te) in enumerate(
        _folds(X, y, groups, scheme, n_splits, n_repeats, config.random_state)
    ):
        X_tr, X_te, y_tr, y_te = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
        if y_tr.nunique() < 2:
            notes.append(f"Fold {fold_id} skipped: one class in its training part.")
            continue
        fold_split = replace(split, X_train=X_tr, y_train=y_tr)
        for key in models:
            cfg = replace(config, model_key=key)
            pipe = build_pipeline(fold_split, cfg, categorical)
            pipe.fit(X_tr, y_tr)
            pred = pipe.predict(X_te)
            score = None
            if binary and hasattr(pipe[-1], "predict_proba"):
                classes = list(pipe[-1].classes_)
                if positive_class in classes:
                    score = pipe.predict_proba(X_te)[:, classes.index(positive_class)]
            metrics = _fold_metrics(y_te.to_numpy(), pred, score, binary, positive_class)
            rows.append({"fold": fold_id, "model": MODEL_CHOICES.get(key, key),
                         "rows": len(te), **metrics})

    folds = pd.DataFrame(rows)
    if folds.empty:
        raise ValueError("No usable folds could be built from these rows.")
    metric_cols = [c for c in folds.columns if c not in ("fold", "model", "rows")]
    summary_rows = []
    for model_label, part in folds.groupby("model", sort=False):
        for metric in metric_cols:
            vals = part[metric].dropna().to_numpy()
            if not len(vals):
                continue
            mean, sd = float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            half = 1.96 * sd / np.sqrt(len(vals))
            summary_rows.append({
                "model": model_label, "metric": metric, "folds": len(vals),
                "mean": round(mean, 4), "std": round(sd, 4),
                "low": round(mean - half, 4), "high": round(mean + half, 4),
                "min": round(float(vals.min()), 4), "max": round(float(vals.max()), 4),
            })
    notes.append(
        "low/high = mean +/- 1.96 standard errors across folds. Folds overlap, "
        "so this understates the true uncertainty."
    )
    return ResamplingResult(
        scheme=scheme,
        n_folds_run=int(folds["fold"].nunique()),
        n_rows=len(X),
        subsampled=subsampled,
        folds=folds.round(4),
        summary=pd.DataFrame(summary_rows),
        notes=notes,
    )
