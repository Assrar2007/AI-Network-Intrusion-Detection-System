"""Building export payloads in memory.

Nothing here writes to disk. Each function returns bytes that Streamlit hands
to the browser through a download button, so data leaves the process only when
the user clicks. Predictions can optionally be exported without the input
feature values, so a results file need not carry flow records.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .evaluation import EvaluationResult
from .training import TrainedModel, config_summary

SYNTHETIC_WARNING = (
    "These results come from SYNTHETIC, GENERATED data. They are a "
    "demonstration of the workflow only and are not evidence of real-world "
    "intrusion-detection performance."
)

GENERAL_CAVEAT = (
    "Model output is a statistical prediction, not a verdict. It can be wrong "
    "in both directions and requires review by a qualified analyst before any "
    "action is taken."
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def results_json(
    model: TrainedModel,
    results: list[EvaluationResult],
    *,
    extra: dict | None = None,
) -> bytes:
    """A machine-readable record of one run: settings, split, metrics."""
    payload = {
        "generated_utc": _timestamp(),
        "tool": "AI Network Intrusion Detection System (educational)",
        "dataset": model.dataset_name,
        "dataset_is_synthetic": model.is_synthetic,
        "split_sizes": model.split_sizes,
        "stratified_split": model.stratified,
        "feature_names": list(model.feature_names),
        "class_names": {str(k): v for k, v in model.class_names.items()},
        "config": config_summary(model.config),
        "train_seconds": round(model.train_seconds, 3),
        "results": [
            {
                "model": r.model_label,
                "split": r.split_name,
                "rows": r.n_rows,
                "metrics": {k: round(v, 6) for k, v in r.headline.items()},
                "per_class": (
                    r.per_class.to_dict("records") if r.per_class is not None else []
                ),
                "confusion_matrix": (
                    r.confusion.to_dict() if r.confusion is not None else {}
                ),
                "notes": r.notes,
            }
            for r in results
        ],
        "caveats": [GENERAL_CAVEAT]
                   + ([SYNTHETIC_WARNING] if model.is_synthetic else []),
    }
    if extra:
        payload["extra"] = extra
    return json.dumps(payload, indent=2, default=str).encode("utf-8")


def metrics_csv(results: list[EvaluationResult]) -> bytes:
    from .evaluation import comparison_table
    return comparison_table(results).to_csv(index=False).encode("utf-8")


def predictions_csv(
    model: TrainedModel,
    X: pd.DataFrame,
    y_true=None,
    *,
    include_features: bool = False,
) -> bytes:
    """Per-row predictions.

    `include_features` is off by default: the export then holds only row
    indices, predicted classes and scores, so flow records are not copied out
    of the session.
    """
    predicted = model.predict(X)
    out = pd.DataFrame({"row": np.asarray(X.index)})
    out["predicted_class"] = [
        model.class_names.get(int(p), str(p)) for p in predicted
    ]
    proba = model.predict_proba(X)
    if proba is not None:
        classes = list(getattr(model.pipeline[-1], "classes_", range(proba.shape[1])))
        for position, cls in enumerate(classes):
            name = model.class_names.get(int(cls), str(cls))
            out[f"score_{name}"] = np.round(proba[:, position], 6)
    if y_true is not None:
        truth = np.asarray(y_true)
        out["actual_class"] = [model.class_names.get(int(t), str(t)) for t in truth]
        out["correct"] = truth == predicted
    if include_features:
        out = pd.concat(
            [out, X.reset_index(drop=True).add_prefix("feature_")], axis=1
        )

    header = (
        f"# generated_utc={_timestamp()}\n"
        f"# dataset={model.dataset_name}\n"
        f"# dataset_is_synthetic={model.is_synthetic}\n"
        f"# model={model.config.model_key} fingerprint={model.fingerprint}\n"
        f"# caveat={GENERAL_CAVEAT}\n"
    )
    if model.is_synthetic:
        header += f"# warning={SYNTHETIC_WARNING}\n"
    return (header + out.to_csv(index=False)).encode("utf-8")


def report_markdown(
    model: TrainedModel, results: list[EvaluationResult]
) -> bytes:
    """A short human-readable results summary naming the dataset and split."""
    from .evaluation import comparison_table

    lines = [
        "# Evaluation summary",
        "",
        f"- Generated (UTC): {_timestamp()}",
        f"- Dataset: **{model.dataset_name}**",
        f"- Data origin: **{'synthetic / generated' if model.is_synthetic else 'user-supplied file'}**",
        f"- Split: {model.split_sizes} "
        f"({'stratified' if model.stratified else 'not stratified'})",
        f"- Model: {model.config.model_key} (settings fingerprint "
        f"`{model.fingerprint}`, seed {model.config.random_state})",
        f"- Features ({len(model.feature_names)}): "
        f"{', '.join(model.feature_names)}",
        "",
        "## Metrics",
        "",
        comparison_table(results).to_markdown(index=False),
        "",
        "## Caveats",
        "",
        f"- {GENERAL_CAVEAT}",
    ]
    if model.is_synthetic:
        lines.append(f"- **{SYNTHETIC_WARNING}**")
    lines += [
        "- This tool does not capture or monitor network traffic. It scores "
        "rows of a CSV file.",
        "- Scores are measured on one dataset and one split; they do not "
        "transfer to other networks, time periods or attack types.",
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")
