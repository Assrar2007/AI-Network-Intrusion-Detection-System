"""Evaluation that does not stop at accuracy.

On an imbalanced problem accuracy is dominated by the majority class, so every
result here is reported alongside per-class precision, recall and F1, a
confusion matrix, and - for binary problems with scores - ROC and
precision-recall curves. PR-AUC is the more informative of the two when
attacks are rare.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

#: Plain-language notes shown next to each headline metric.
METRIC_GLOSSARY: dict[str, str] = {
    "accuracy": "Share of all rows classified correctly. Misleading when one "
                "class dominates - a model that never flags an attack still "
                "scores well.",
    "balanced_accuracy": "Mean recall across classes; unaffected by class "
                         "imbalance.",
    "precision": "Of the rows flagged as attack, the share that really were. "
                 "Low precision means analysts chase false alarms.",
    "recall": "Of the real attacks, the share that were flagged. Low recall "
              "means attacks are missed.",
    "f1": "Harmonic mean of precision and recall - one number when both "
          "matter equally.",
    "roc_auc": "Probability the model scores a random attack above a random "
               "benign flow. Stays optimistic under heavy imbalance.",
    "pr_auc": "Area under the precision-recall curve (average precision). The "
              "more honest summary when attacks are rare; compare it to the "
              "attack base rate, not to 0.5.",
    "mcc": "Matthews correlation coefficient: a single balanced score from "
           "-1 to 1, where 0 is chance.",
    "brier": "Mean squared gap between the raw positive-class score and the "
             "0/1 outcome. Lower is better; compare it with the reference "
             "that always predicts the base rate.",
}

#: Shown wherever binary precision / recall / F1 are reported.
BINARY_METRIC_NOTE = (
    "Binary problem: precision, recall and F1 are computed for the positive "
    "class (attack) only."
)
MULTICLASS_METRIC_NOTE = (
    "Multi-class problem: precision, recall and F1 are macro averages - every "
    "class counts equally regardless of size, so a rare class that is always "
    "missed pulls them down. ROC and precision-recall curves are binary-only "
    "and are not shown."
)


@dataclass
class EvaluationResult:
    """Metrics for one model on one named split."""

    model_label: str
    split_name: str
    dataset_name: str
    is_synthetic: bool
    n_rows: int
    class_names: dict[int, str]
    headline: dict[str, float] = field(default_factory=dict)
    per_class: pd.DataFrame | None = None
    confusion: pd.DataFrame | None = None
    roc_curve: pd.DataFrame | None = None
    pr_curve: pd.DataFrame | None = None
    positive_rate: float = 0.0
    notes: list[str] = field(default_factory=list)

    def headline_frame(self) -> pd.DataFrame:
        return pd.DataFrame({
            "metric": list(self.headline),
            "value": [round(v, 4) for v in self.headline.values()],
            "what it means": [METRIC_GLOSSARY.get(k, "") for k in self.headline],
        })

    def provenance(self) -> str:
        kind = "SYNTHETIC DEMO DATA" if self.is_synthetic else "uploaded dataset"
        return (
            f"{self.model_label} on the {self.split_name} split of "
            f"{self.dataset_name} ({kind}), {self.n_rows:,} rows."
        )


def _confusion_frame(y_true, y_pred, class_names: dict[int, str]) -> pd.DataFrame:
    labels = sorted(class_names)
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    names = [class_names[i] for i in labels]
    return pd.DataFrame(matrix,
                        index=pd.Index(names, name="actual"),
                        columns=pd.Index(names, name="predicted"))


def _per_class_frame(y_true, y_pred, class_names: dict[int, str]) -> pd.DataFrame:
    labels = sorted(class_names)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return pd.DataFrame({
        "class": [class_names[i] for i in labels],
        "precision": np.round(precision, 4),
        "recall": np.round(recall, 4),
        "f1": np.round(f1, 4),
        "support": support,
    })


def evaluate(
    y_true,
    y_pred,
    *,
    y_score: np.ndarray | None = None,
    model_label: str,
    split_name: str,
    dataset_name: str,
    is_synthetic: bool,
    class_names: dict[int, str] | None = None,
    positive_class: int = 1,
) -> EvaluationResult:
    """Compute every metric the app reports for one model on one split.

    `y_score` is the predicted probability of the positive class, where the
    estimator provides one; without it ROC/PR curves are skipped rather than
    approximated.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    names = class_names or {0: "benign", 1: "attack"}
    binary = len(names) == 2

    result = EvaluationResult(
        model_label=model_label,
        split_name=split_name,
        dataset_name=dataset_name,
        is_synthetic=is_synthetic,
        n_rows=int(len(y_true)),
        class_names=names,
    )
    if result.n_rows == 0:
        result.notes.append("Split is empty; nothing to evaluate.")
        return result

    average = "binary" if binary else "macro"
    kwargs = {"zero_division": 0}
    if binary:
        kwargs["pos_label"] = positive_class

    result.headline = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=average, **kwargs)),
        "recall": float(recall_score(y_true, y_pred, average=average, **kwargs)),
        "f1": float(f1_score(y_true, y_pred, average=average, **kwargs)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }
    result.positive_rate = float(np.mean(y_true == positive_class)) if binary else 0.0
    result.per_class = _per_class_frame(y_true, y_pred, names)
    result.confusion = _confusion_frame(y_true, y_pred, names)
    if binary:
        result.notes.append(BINARY_METRIC_NOTE.replace(
            "(attack)", f"({names.get(positive_class, positive_class)})"))
    else:
        result.notes.append(MULTICLASS_METRIC_NOTE)
    result.notes.extend(_undefined_metric_notes(y_true, y_pred, names))

    if binary and y_score is not None and len(np.unique(y_true)) == 2:
        score = np.asarray(y_score, dtype="float64")
        result.headline["roc_auc"] = float(roc_auc_score(y_true, score))
        result.headline["pr_auc"] = float(average_precision_score(y_true, score))
        fpr, tpr, _ = roc_curve(y_true, score, pos_label=positive_class)
        result.roc_curve = pd.DataFrame({"fpr": fpr, "tpr": tpr})
        prec, rec, _ = precision_recall_curve(y_true, score, pos_label=positive_class)
        result.pr_curve = pd.DataFrame({"recall": rec, "precision": prec})
        result.notes.append(
            f"The attack base rate on this split is {result.positive_rate:.2%}; "
            "a model with no skill scores a PR-AUC of about that value."
        )
    elif binary and y_score is not None:
        result.notes.append(
            "Only one class is present in this split, so ROC-AUC and PR-AUC "
            "are undefined and are not reported."
        )
    elif binary and y_score is None:
        result.notes.append(
            "This estimator exposes no probability scores, so ROC and "
            "precision-recall curves are not shown."
        )

    if result.positive_rate and result.positive_rate < 0.05:
        result.notes.append(
            "Classes are heavily imbalanced; read recall and PR-AUC rather "
            "than accuracy."
        )
    return result


def _undefined_metric_notes(y_true, y_pred, names: dict[int, str]) -> list[str]:
    """Say where a metric is undefined and was reported as 0 instead."""
    notes = []
    absent = [names[c] for c in sorted(names) if not np.any(y_true == c)]
    never = [names[c] for c in sorted(names)
             if np.any(y_true == c) and not np.any(y_pred == c)]
    if absent:
        notes.append(
            "No rows of class(es) " + ", ".join(absent) + " in this split: "
            "their recall is undefined and is shown as 0."
        )
    if never:
        notes.append(
            "The model never predicted class(es) " + ", ".join(never) + ": "
            "their precision is undefined and is shown as 0."
        )
    return notes


def evaluate_model(
    model,
    X: pd.DataFrame,
    y,
    *,
    split_name: str,
    model_label: str | None = None,
) -> EvaluationResult:
    """Evaluate a `TrainedModel` on a split, pulling provenance off the model."""
    from .training import MODEL_CHOICES

    y_pred = model.predict(X)
    y_score = model.positive_scores(X)
    positive = getattr(model, "positive_class", 1)

    return evaluate(
        y, y_pred,
        y_score=y_score,
        model_label=model_label or MODEL_CHOICES.get(model.config.model_key,
                                                     model.config.model_key),
        split_name=split_name,
        dataset_name=model.dataset_name,
        is_synthetic=model.is_synthetic,
        class_names=model.class_names,
        positive_class=1 if positive is None else positive,
    )


def comparison_table(results: list[EvaluationResult]) -> pd.DataFrame:
    """One row per model, for side-by-side comparison against the baselines."""
    rows = []
    for res in results:
        row = {"model": res.model_label, "split": res.split_name,
               "rows": res.n_rows, "dataset": res.dataset_name,
               "dataset_is_synthetic": res.is_synthetic}
        row.update({k: round(v, 4) for k, v in res.headline.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def threshold_table(
    y_true, y_score, *, positive_class: int = 1, negative_class: int | None = None,
    steps: int = 19,
) -> pd.DataFrame:
    """Precision/recall/F1 and error counts across decision thresholds.

    There is no universally correct threshold: raising it trades recall for
    precision (fewer false alarms, more missed attacks), and the right balance
    depends on the cost of each error where the model would be used. Choose it
    on the validation split, never on the test split.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype="float64")
    if negative_class is None:
        negative_class = 1 - positive_class
    is_pos = y_true == positive_class
    rows = []
    for threshold in np.linspace(0.05, 0.95, steps):
        flagged = y_score >= threshold
        y_pred = np.where(flagged, positive_class, negative_class)
        rows.append({
            "threshold": round(float(threshold), 3),
            "precision": round(float(precision_score(
                y_true, y_pred, pos_label=positive_class, zero_division=0)), 4),
            "recall": round(float(recall_score(
                y_true, y_pred, pos_label=positive_class, zero_division=0)), 4),
            "f1": round(float(f1_score(
                y_true, y_pred, pos_label=positive_class, zero_division=0)), 4),
            "flagged": int(np.sum(flagged)),
            "true_positives": int(np.sum(flagged & is_pos)),
            "false_positives": int(np.sum(flagged & ~is_pos)),
            "false_negatives": int(np.sum(~flagged & is_pos)),
            "true_negatives": int(np.sum(~flagged & ~is_pos)),
        })
    return pd.DataFrame(rows)


@dataclass
class CalibrationCheck:
    """How well raw positive-class scores match observed frequencies.

    This *evaluates* the scores; it does not calibrate them. A small Brier
    score and a reliability curve near the diagonal on one split are weak
    evidence; they do not make the scores trustworthy likelihoods elsewhere.
    """

    split_name: str
    n_rows: int
    brier: float
    brier_reference: float
    table: pd.DataFrame
    notes: list[str] = field(default_factory=list)


#: Minimum rows and positives for a calibration check to be shown at all.
MIN_CALIBRATION_ROWS = 100
MIN_CALIBRATION_POSITIVES = 20


def calibration_check(
    y_true, y_score, *, positive_class: int = 1, split_name: str,
    n_bins: int = 10,
) -> CalibrationCheck | None:
    """Brier score and a quantile-binned reliability table, when valid.

    Returns ``None`` when the split is too small, has one class only, or has
    too few positives for bin frequencies to mean anything.
    """
    y_true = np.asarray(y_true)
    score = np.asarray(y_score, dtype="float64")
    target = (y_true == positive_class).astype(int)
    n_pos = int(target.sum())
    if (len(target) < MIN_CALIBRATION_ROWS or n_pos < MIN_CALIBRATION_POSITIVES
            or n_pos == len(target)):
        return None
    base = float(target.mean())
    brier = float(brier_score_loss(target, score))
    reference = float(np.mean((base - target) ** 2))
    bins = pd.qcut(score, q=min(n_bins, len(np.unique(score))), duplicates="drop")
    frame = pd.DataFrame({"score": score, "outcome": target, "bin": bins})
    table = (
        frame.groupby("bin", observed=True)
        .agg(mean_score=("score", "mean"), observed_rate=("outcome", "mean"),
             rows=("outcome", "size"))
        .reset_index(drop=True)
        .round(4)
    )
    check = CalibrationCheck(split_name, len(target), brier, reference, table)
    check.notes.append(
        "These are the estimator's raw scores, not calibrated probabilities. "
        "Points far from the diagonal mean a score of, say, 0.8 does not "
        "correspond to an 80% observed rate on this split."
    )
    if brier >= reference:
        check.notes.append(
            "The Brier score is no better than always predicting the base "
            "rate; the scores carry little usable probability information."
        )
    return check
