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
}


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
    proba = model.predict_proba(X)
    y_score = None
    if proba is not None and proba.shape[1] == 2:
        classes = list(getattr(model.pipeline[-1], "classes_", [0, 1]))
        if 1 in classes:
            y_score = proba[:, classes.index(1)]

    return evaluate(
        y, y_pred,
        y_score=y_score,
        model_label=model_label or MODEL_CHOICES.get(model.config.model_key,
                                                     model.config.model_key),
        split_name=split_name,
        dataset_name=model.dataset_name,
        is_synthetic=model.is_synthetic,
        class_names=model.class_names,
    )


def comparison_table(results: list[EvaluationResult]) -> pd.DataFrame:
    """One row per model, for side-by-side comparison against the baselines."""
    rows = []
    for res in results:
        row = {"model": res.model_label, "split": res.split_name,
               "rows": res.n_rows}
        row.update({k: round(v, 4) for k, v in res.headline.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def threshold_table(
    y_true, y_score, *, positive_class: int = 1, steps: int = 19
) -> pd.DataFrame:
    """Precision/recall/F1 across decision thresholds.

    The default 0.5 cut-off is rarely the right operating point: raising it
    trades recall for precision (fewer false alarms, more missed attacks).
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype="float64")
    rows = []
    for threshold in np.linspace(0.05, 0.95, steps):
        y_pred = np.where(y_score >= threshold, positive_class,
                          1 - positive_class)
        rows.append({
            "threshold": round(float(threshold), 3),
            "precision": round(float(precision_score(
                y_true, y_pred, pos_label=positive_class, zero_division=0)), 4),
            "recall": round(float(recall_score(
                y_true, y_pred, pos_label=positive_class, zero_division=0)), 4),
            "f1": round(float(f1_score(
                y_true, y_pred, pos_label=positive_class, zero_division=0)), 4),
            "flagged": int(np.sum(y_pred == positive_class)),
        })
    return pd.DataFrame(rows)
