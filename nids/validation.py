"""Validation and cleaning of an uploaded network-flow table.

Every check produces a structured issue so the UI can explain exactly what is
wrong with a file instead of raising an opaque exception.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from .schema import FlowSchema, is_benign, normalise_columns

Severity = Literal["error", "warning", "info"]

#: Hard limits. They bound memory use and keep the UI responsive; they are not
#: security controls.
# 200 MB, stated the way people read it, and deliberately a little stricter
# than server.maxUploadSize = 200 in .streamlit/config.toml so this check is
# the one that reports the problem, with an explanation.
MAX_FILE_BYTES = 200 * 1000 * 1000
MAX_ROWS = 500_000
MAX_COLUMNS = 500
MIN_ROWS = 50
MIN_FEATURES = 2
MIN_ROWS_PER_CLASS = 10


@dataclass(frozen=True)
class Issue:
    severity: Severity
    code: str
    message: str

    def __str__(self) -> str:  # pragma: no cover - display helper
        return f"[{self.severity}] {self.code}: {self.message}"


@dataclass
class ValidationReport:
    """Outcome of validating one table."""

    schema_key: str
    n_rows_in: int = 0
    n_rows_out: int = 0
    n_features: int = 0
    feature_names: list[str] = field(default_factory=list)
    categorical_features: list[str] = field(default_factory=list)
    label_column: str = "label"
    class_counts: dict[str, int] = field(default_factory=dict)
    label_mapping: dict[str, int] = field(default_factory=dict)
    n_duplicates_removed: int = 0
    n_rows_dropped_missing_label: int = 0
    n_nonfinite_cells: int = 0
    issues: list[Issue] = field(default_factory=list)

    def add(self, severity: Severity, code: str, message: str) -> None:
        self.issues.append(Issue(severity, code, message))

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors


def check_file_size(n_bytes: int) -> Issue | None:
    """Return an error issue if an upload is too large to accept."""
    if n_bytes > MAX_FILE_BYTES:
        return Issue(
            "error",
            "file_too_large",
            f"File is {n_bytes / 1e6:.1f} MB; the limit is "
            f"{MAX_FILE_BYTES / 1e6:.0f} MB. Sample the file before uploading.",
        )
    return None


def _coerce_numeric(frame: pd.DataFrame, columns: list[str]) -> tuple[pd.DataFrame, int]:
    """Coerce columns to float and replace +/-inf with NaN.

    Flow exporters emit 'Infinity' and 'NaN' strings in rate columns; those
    become missing values rather than silently breaking the model.
    """
    out = frame.copy()
    n_nonfinite = 0
    for col in columns:
        series = pd.to_numeric(out[col], errors="coerce").astype("float64")
        bad = ~np.isfinite(series.to_numpy(dtype="float64", na_value=np.nan))
        n_nonfinite += int(bad.sum())
        out[col] = series.where(np.isfinite(series.to_numpy(dtype="float64", na_value=np.nan)))
    return out, n_nonfinite


def validate_dataframe(
    frame: pd.DataFrame,
    schema: FlowSchema,
    *,
    label_column: str | None = None,
    drop_duplicates: bool = True,
    binary_labels: bool = True,
) -> tuple[pd.DataFrame | None, ValidationReport]:
    """Validate and clean `frame` against `schema`.

    Returns the cleaned frame (features + an integer ``label`` column) and a
    report. The frame is ``None`` when validation failed.

    The cleaning here is dataset-wide and label-independent (renaming, type
    coercion, duplicate removal). No imputation or scaling happens at this
    stage; those are fitted on the training split only, in `preprocessing`.
    """
    report = ValidationReport(schema_key=schema.key)
    report.n_rows_in = len(frame)

    if frame.shape[1] > MAX_COLUMNS:
        report.add("error", "too_many_columns",
                   f"{frame.shape[1]} columns exceeds the limit of {MAX_COLUMNS}.")
        return None, report
    if report.n_rows_in > MAX_ROWS:
        report.add("error", "too_many_rows",
                   f"{report.n_rows_in:,} rows exceeds the limit of {MAX_ROWS:,}. "
                   "Take a random sample before uploading.")
        return None, report
    if report.n_rows_in == 0:
        report.add("error", "empty_file", "The file contains no data rows.")
        return None, report

    work = frame.copy()
    work.columns = normalise_columns(work.columns)

    if len(set(work.columns)) != len(work.columns):
        dupes = sorted({c for c in work.columns if list(work.columns).count(c) > 1})
        report.add("error", "duplicate_columns",
                   f"Columns collide after normalisation: {', '.join(dupes)}.")
        return None, report

    target = (label_column or schema.label_column)
    from .schema import normalise_name
    target = normalise_name(target)
    report.label_column = target

    if target not in work.columns:
        report.add("error", "missing_label",
                   f"No label column named {target!r}. Available columns: "
                   f"{', '.join(sorted(work.columns)[:25])}"
                   + (" ..." if work.shape[1] > 25 else ""))
        return None, report

    missing_required = [
        c for c in schema.required_features if c not in work.columns
    ]
    if missing_required:
        report.add("error", "missing_required_columns",
                   f"Schema '{schema.title}' needs: {', '.join(missing_required)}.")
        return None, report

    # ---- labels -------------------------------------------------------
    labels_raw = work[target]
    n_missing_label = int(labels_raw.isna().sum())
    if n_missing_label:
        work = work.loc[labels_raw.notna()].copy()
        labels_raw = work[target]
        report.n_rows_dropped_missing_label = n_missing_label
        report.add("warning", "missing_labels",
                   f"Dropped {n_missing_label:,} rows with no label.")
    if work.empty:
        report.add("error", "no_labelled_rows", "No rows have a usable label.")
        return None, report

    raw_values = labels_raw.astype(str).str.strip()
    if binary_labels:
        mapped = (~raw_values.map(lambda v: is_benign(v, schema))).astype("int64")
        report.label_mapping = {"benign": 0, "attack": 1}
        class_names = {0: "benign", 1: "attack"}
        observed = sorted(raw_values.unique())
        report.add("info", "label_mapping",
                   f"{len(observed)} distinct raw label value(s) mapped to "
                   f"benign/attack: {', '.join(observed[:12])}"
                   + (" ..." if len(observed) > 12 else ""))
    else:
        categories = sorted(raw_values.unique())
        if len(categories) > 50:
            report.add("error", "too_many_classes",
                       f"{len(categories)} distinct labels; use binary mapping "
                       "or aggregate rare classes first.")
            return None, report
        lookup = {name: idx for idx, name in enumerate(categories)}
        mapped = raw_values.map(lookup).astype("int64")
        report.label_mapping = lookup
        class_names = {v: k for k, v in lookup.items()}

    # ---- features -----------------------------------------------------
    feature_frame = work.drop(columns=[target])
    categorical = [c for c in schema.categorical_features if c in feature_frame.columns]
    # pandas >= 3 gives text columns a dedicated string dtype rather than
    # object, so test for "not numeric" instead of for object dtype.
    object_like = [
        c for c in feature_frame.columns
        if c not in categorical
        and not pd.api.types.is_numeric_dtype(feature_frame[c])
    ]
    for col in object_like:
        converted = pd.to_numeric(feature_frame[col], errors="coerce")
        if converted.notna().mean() < 0.5:
            categorical.append(col)

    numeric = [c for c in feature_frame.columns if c not in categorical]
    if numeric:
        feature_frame, n_nonfinite = _coerce_numeric(feature_frame, numeric)
        report.n_nonfinite_cells = n_nonfinite
        if n_nonfinite:
            report.add("warning", "nonfinite_values",
                       f"{n_nonfinite:,} missing/infinite numeric cells found; "
                       "they are imputed during training, fitted on the "
                       "training split only.")

    all_nan = [c for c in numeric if feature_frame[c].isna().all()]
    if all_nan:
        feature_frame = feature_frame.drop(columns=all_nan)
        numeric = [c for c in numeric if c not in all_nan]
        report.add("warning", "unusable_columns",
                   f"Dropped {len(all_nan)} column(s) with no usable values: "
                   f"{', '.join(all_nan[:10])}.")

    constant = [
        c for c in numeric
        if feature_frame[c].nunique(dropna=True) <= 1
    ]
    if constant:
        report.add("warning", "constant_columns",
                   f"{len(constant)} column(s) hold a single value and carry no "
                   f"signal: {', '.join(constant[:10])}.")

    high_cardinality = [
        c for c in categorical if feature_frame[c].nunique(dropna=True) > 100
    ]
    if high_cardinality:
        feature_frame = feature_frame.drop(columns=high_cardinality)
        categorical = [c for c in categorical if c not in high_cardinality]
        report.add("warning", "high_cardinality_dropped",
                   f"Dropped {len(high_cardinality)} categorical column(s) with "
                   f">100 distinct values: {', '.join(high_cardinality[:10])}.")

    if len(feature_frame.columns) < MIN_FEATURES:
        report.add("error", "too_few_features",
                   f"Only {len(feature_frame.columns)} usable feature column(s); "
                   f"at least {MIN_FEATURES} are needed.")
        return None, report

    cleaned = feature_frame.copy()
    cleaned["label"] = mapped.to_numpy()

    if drop_duplicates:
        before = len(cleaned)
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        removed = before - len(cleaned)
        report.n_duplicates_removed = removed
        if removed:
            report.add("warning", "duplicates_removed",
                       f"Removed {removed:,} exactly duplicated rows "
                       f"({removed / before:.1%} of the file). Duplicates left "
                       "in place leak between splits and inflate scores.")

    counts = cleaned["label"].value_counts().sort_index()
    report.class_counts = {
        str(class_names.get(int(k), int(k))): int(v) for k, v in counts.items()
    }

    if len(counts) < 2:
        report.add("error", "single_class",
                   "Only one class is present after mapping; a classifier "
                   "cannot be trained or evaluated.")
        return None, report

    too_small = {k: v for k, v in report.class_counts.items() if v < MIN_ROWS_PER_CLASS}
    if too_small:
        report.add("error", "class_too_small",
                   "These classes have too few rows for a stratified split: "
                   + ", ".join(f"{k} ({v})" for k, v in too_small.items())
                   + f". At least {MIN_ROWS_PER_CLASS} rows per class are needed.")
        return None, report

    if len(cleaned) < MIN_ROWS:
        report.add("error", "too_few_rows",
                   f"{len(cleaned):,} usable rows; at least {MIN_ROWS} are needed.")
        return None, report

    minority = min(report.class_counts.values()) / len(cleaned)
    if minority < 0.05:
        report.add("warning", "severe_imbalance",
                   f"The smallest class is {minority:.2%} of the data. Accuracy "
                   "is meaningless here - read recall and PR-AUC instead, and "
                   "consider balanced class weights.")

    report.n_rows_out = len(cleaned)
    report.n_features = len(cleaned.columns) - 1
    report.feature_names = [c for c in cleaned.columns if c != "label"]
    report.categorical_features = categorical
    return cleaned, report
