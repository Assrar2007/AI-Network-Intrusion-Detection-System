"""Validation and cleaning of an uploaded network-flow table.

Every check produces a structured issue so the UI can explain exactly what is
wrong with a file instead of raising an opaque exception.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from .schema import IDENTIFIER_COLUMNS, FlowSchema, is_benign, normalise_columns, normalise_name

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
    #: Raw label value -> integer class, for every raw value observed.
    raw_label_mapping: dict[str, int] = field(default_factory=dict)
    #: Row count per raw label value, before mapping.
    raw_label_counts: dict[str, int] = field(default_factory=dict)
    #: Name of the class treated as "positive" (binary mode only).
    positive_class_name: str | None = None
    #: Identifier / annotation columns kept out of the features.
    metadata_columns: list[str] = field(default_factory=list)
    #: Values of `metadata_columns`, row-aligned with the cleaned frame.
    metadata: pd.DataFrame | None = None
    #: Features that on their own determine the label exactly.
    suspected_label_leaks: list[str] = field(default_factory=list)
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
    benign_values: list[str] | tuple[str, ...] | None = None,
    exclude_identifiers: bool = True,
) -> tuple[pd.DataFrame | None, ValidationReport]:
    """Validate and clean `frame` against `schema`.

    Returns the cleaned frame (features + an integer ``label`` column) and a
    report. The frame is ``None`` when validation failed.

    The cleaning here is dataset-wide and label-independent (renaming, type
    coercion, duplicate removal). No imputation or scaling happens at this
    stage; those are fitted on the training split only, in `preprocessing`.

    `benign_values` lists the raw label values that map to class 0 in binary
    mode; when omitted, the schema's documented benign labels are used. Every
    other raw value maps to class 1 ("attack"), and the full raw-to-class
    mapping is recorded in the report.

    With `exclude_identifiers` (the default), identifier columns such as IP
    addresses, flow IDs and timestamps, and the schema's annotation columns,
    are kept out of the features and returned in `report.metadata`.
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
    original = [str(c) for c in work.columns]
    work.columns = normalise_columns(work.columns)

    empty = [o for o, c in zip(original, work.columns) if not c]
    if empty:
        report.add("error", "unnamed_columns",
                   f"{len(empty)} column name(s) contain no letters or digits "
                   "and cannot be matched. Rename them and upload again.")
        return None, report

    if len(set(work.columns)) != len(work.columns):
        dupes = sorted({c for c in work.columns if list(work.columns).count(c) > 1})
        sources = [
            f"{d} <- " + " / ".join(repr(o[:40]) for o, c in zip(original, work.columns) if c == d)
            for d in dupes[:5]
        ]
        report.add("error", "duplicate_columns",
                   "Columns collide after normalisation (names are compared "
                   "case- and punctuation-insensitively): " + "; ".join(sources)
                   + ". Rename one of each pair and upload again.")
        return None, report

    target = normalise_name(label_column or schema.label_column)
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
    report.raw_label_counts = {
        str(k): int(v) for k, v in raw_values.value_counts().items()
    }
    if binary_labels:
        if benign_values:
            chosen = {normalise_name(v) for v in benign_values}
            benign_mask = raw_values.map(normalise_name).isin(chosen)
            if not benign_mask.any():
                report.add("error", "benign_label_absent",
                           "None of the selected benign label values occur in "
                           "the label column.")
                return None, report
            source = "your selection"
        else:
            benign_mask = raw_values.map(lambda v: is_benign(v, schema))
            source = f"the {schema.title} defaults"
        mapped = (~benign_mask).astype("int64")
        report.label_mapping = {"benign": 0, "attack": 1}
        report.positive_class_name = "attack"
        class_names = {0: "benign", 1: "attack"}
        raw_map = (
            pd.DataFrame({"raw": raw_values, "cls": mapped})
            .drop_duplicates("raw").set_index("raw")["cls"]
        )
        report.raw_label_mapping = {str(k): int(v) for k, v in raw_map.items()}
        benign_raw = sorted(k for k, v in report.raw_label_mapping.items() if v == 0)
        attack_raw = sorted(k for k, v in report.raw_label_mapping.items() if v == 1)
        report.add("info", "label_mapping",
                   f"Binary mapping from {source}. benign (class 0): "
                   f"{', '.join(benign_raw[:12]) or 'none'}"
                   + (" ..." if len(benign_raw) > 12 else "")
                   + f". attack (class 1, the positive class): "
                   f"{', '.join(attack_raw[:12]) or 'none'}"
                   + (" ..." if len(attack_raw) > 12 else "") + ".")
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
        report.raw_label_mapping = dict(lookup)
        if len(categories) == 2:
            report.add("info", "two_label_multiclass",
                       "Only two label values exist. In multi-class mode the "
                       f"second alphabetically ({categories[1]}) is treated as "
                       "class 1 for precision/recall; switch on benign/attack "
                       "mapping to choose the positive class explicitly.")
        class_names = {v: k for k, v in lookup.items()}

    # ---- identifiers / annotations -------------------------------------
    feature_frame = work.drop(columns=[target])
    metadata = pd.DataFrame(index=feature_frame.index)
    if exclude_identifiers:
        excluded = [
            c for c in feature_frame.columns
            if c in IDENTIFIER_COLUMNS or c in schema.annotation_columns
        ]
        if excluded:
            metadata = feature_frame[excluded].copy()
            feature_frame = feature_frame.drop(columns=excluded)
            report.metadata_columns = excluded
            report.add("info", "identifiers_excluded",
                       f"Kept {len(excluded)} identifier/annotation column(s) "
                       f"out of the features: {', '.join(excluded)}. They name "
                       "hosts, connections, times or label annotations rather "
                       "than flow behaviour, and would let a model memorise "
                       "them. They remain available for group- or time-aware "
                       "splitting.")

    # ---- features -----------------------------------------------------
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
        keep = ~cleaned.duplicated()
        cleaned = cleaned.loc[keep]
        metadata = metadata.loc[keep]
        removed = before - len(cleaned)
        report.n_duplicates_removed = removed
        if removed:
            report.add("warning", "duplicates_removed",
                       f"Removed {removed:,} exactly duplicated rows "
                       f"({removed / before:.1%} of the file). Duplicates left "
                       "in place leak between splits and inflate scores.")

    cleaned = cleaned.reset_index(drop=True)
    metadata = metadata.reset_index(drop=True)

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

    report.suspected_label_leaks = _label_leak_candidates(cleaned)
    if report.suspected_label_leaks:
        report.add("warning", "possible_label_leak",
                   "These feature(s) on their own determine the label exactly: "
                   + ", ".join(report.suspected_label_leaks[:10])
                   + ". That is either genuinely trivial data or a column that "
                   "encodes the label; check before trusting high scores.")

    report.n_rows_out = len(cleaned)
    report.metadata = metadata if report.metadata_columns else None
    report.n_features = len(cleaned.columns) - 1
    report.feature_names = [c for c in cleaned.columns if c != "label"]
    report.categorical_features = categorical
    return cleaned, report


def _label_leak_candidates(cleaned: pd.DataFrame, max_values: int = 50) -> list[str]:
    """Low-cardinality features whose every value maps to exactly one label.

    Only columns with few distinct values are checked: a continuous feature is
    trivially "pure" when almost every value is unique, which says nothing.
    """
    out = []
    labels = cleaned["label"]
    for col in cleaned.columns:
        if col == "label":
            continue
        series = cleaned[col]
        n_unique = series.nunique(dropna=True)
        if n_unique < 2 or n_unique > max_values or n_unique > len(series) // 5:
            continue
        purity = labels.groupby(series, dropna=True).nunique()
        if (purity == 1).all():
            out.append(col)
    return out
