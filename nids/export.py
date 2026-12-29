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


SCORE_CAVEAT = (
    "score_* values are the estimator's raw, uncalibrated outputs. They rank "
    "rows; they are not probabilities that an intrusion occurred."
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _versions() -> dict[str, str]:
    import sklearn

    from . import __version__
    return {"nids": __version__, "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__, "numpy": np.__version__}


def run_provenance(model: TrainedModel) -> dict:
    """Everything needed to identify, and re-run, the evaluation."""
    names = model.class_names
    return {
        "dataset": model.dataset_name,
        "dataset_is_synthetic": model.is_synthetic,
        "data_origin": ("synthetic / generated - not real traffic"
                        if model.is_synthetic else "user-supplied file"),
        "dataset_fingerprint": model.dataset_fingerprint,
        "rows_used": model.n_rows_used,
        "split_sizes": model.split_sizes,
        "split_strategy": model.split_strategy,
        "split_column": model.split_column or None,
        "stratified_split": model.stratified,
        "split_notes": list(model.split_notes),
        "random_seed": model.config.random_state,
        "config_fingerprint": model.fingerprint,
        "class_names": {str(k): v for k, v in names.items()},
        "positive_class": (names.get(model.positive_class)
                           if model.positive_class is not None else None),
        "raw_label_mapping": {k: names.get(v, v)
                              for k, v in model.raw_label_mapping.items()},
        "software_versions": _versions(),
        "live_traffic": "not implemented",
    }


def results_json(
    model: TrainedModel,
    results: list[EvaluationResult],
    *,
    extra: dict | None = None,
    baseline_results: list[EvaluationResult] | None = None,
    resampling=None,
    calibration=None,
    diagnostics: dict | None = None,
) -> bytes:
    """A machine-readable record of one run: settings, split, metrics."""
    all_results = list(results) + list(baseline_results or [])
    payload = {
        "generated_utc": _timestamp(),
        "tool": "AI Network Intrusion Detection System (educational)",
        "provenance": run_provenance(model),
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
            for r in all_results
        ],
        "caveats": [GENERAL_CAVEAT]
                   + ([SYNTHETIC_WARNING] if model.is_synthetic else []),
    }
    if resampling is not None:
        payload["repeated_resampling"] = {
            "scheme": resampling.scheme,
            "folds": resampling.n_folds_run,
            "rows": resampling.n_rows,
            "subsampled": resampling.subsampled,
            "summary": resampling.summary.to_dict("records"),
            "notes": resampling.notes,
        }
    if calibration is not None:
        payload["score_calibration_check"] = {
            "split": calibration.split_name,
            "rows": calibration.n_rows,
            "brier": round(calibration.brier, 6),
            "brier_base_rate_reference": round(calibration.brier_reference, 6),
            "reliability": calibration.table.to_dict("records"),
            "notes": calibration.notes,
        }
    if diagnostics:
        payload["data_diagnostics"] = diagnostics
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
        f"# dataset_fingerprint={model.dataset_fingerprint}\n"
        f"# model={model.config.model_key} fingerprint={model.fingerprint}\n"
        f"# split_strategy={model.split_strategy} seed={model.config.random_state}\n"
        f"# features_included={include_features}\n"
        f"# caveat={GENERAL_CAVEAT}\n"
        f"# scores={SCORE_CAVEAT}\n"
    )
    if model.is_synthetic:
        header += f"# warning={SYNTHETIC_WARNING}\n"
    return (header + out.to_csv(index=False)).encode("utf-8")


def report_markdown(
    model: TrainedModel,
    results: list[EvaluationResult],
    *,
    baseline_results: list[EvaluationResult] | None = None,
    resampling=None,
    calibration=None,
) -> bytes:
    """A short human-readable results summary naming the dataset and split."""
    from .evaluation import comparison_table

    prov = run_provenance(model)
    lines = [
        "# Evaluation summary",
        "",
    ]
    if model.is_synthetic:
        lines += [f"> **{SYNTHETIC_WARNING}**", ""]
    lines += [
        f"- Generated (UTC): {_timestamp()}",
        f"- Dataset: **{model.dataset_name}**",
        f"- Data origin: **{'synthetic / generated' if model.is_synthetic else 'user-supplied file'}**",
        f"- Dataset fingerprint: `{model.dataset_fingerprint or 'n/a'}`; "
        f"rows used: {model.n_rows_used:,}",
        f"- Split: {model.split_sizes}, strategy **{model.split_strategy}**"
        + (f" on `{model.split_column}`" if model.split_column else "")
        + f" ({'stratified' if model.stratified else 'not stratified'})",
        f"- Classes: {prov['class_names']}; positive class: "
        f"{prov['positive_class'] or 'n/a (multi-class)'}",
        f"- Raw label mapping: {prov['raw_label_mapping'] or 'n/a'}",
        f"- Model: {model.config.model_key} (settings fingerprint "
        f"`{model.fingerprint}`, seed {model.config.random_state})",
        f"- Features ({len(model.feature_names)}): "
        f"{', '.join(model.feature_names)}",
        "",
        "## Metrics",
        "",
        comparison_table(list(results) + list(baseline_results or [])
                         ).drop(columns=["dataset", "dataset_is_synthetic"]
                                ).to_markdown(index=False),
        "",
    ]
    if resampling is not None:
        lines += [
            f"## Repeated resampling ({resampling.scheme}, "
            f"{resampling.n_folds_run} folds, {resampling.n_rows:,} "
            "development rows; test split not used)",
            "",
            resampling.summary.to_markdown(index=False),
            "",
        ] + [f"- {n}" for n in resampling.notes] + [""]
    if calibration is not None:
        lines += [
            f"## Score calibration check ({calibration.split_name} split)",
            "",
            f"- Brier score {calibration.brier:.4f} vs base-rate reference "
            f"{calibration.brier_reference:.4f}",
        ] + [f"- {n}" for n in calibration.notes] + [""]
    lines += [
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
        f"- {SCORE_CAVEAT}",
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")
