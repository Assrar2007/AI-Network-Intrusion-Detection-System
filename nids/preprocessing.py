"""Preprocessing pipelines.

Everything stateful (imputation statistics, scaling parameters, one-hot
categories) lives inside a scikit-learn `ColumnTransformer` that is fitted on
the training split alone and then applied unchanged to validation and test
data. Feature names and their order are carried by the pipeline, so inference
cannot silently reorder columns.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def split_feature_types(
    frame: pd.DataFrame, categorical: list[str] | None = None
) -> tuple[list[str], list[str]]:
    """Return (numeric_columns, categorical_columns) in the frame's own order."""
    declared = set(categorical or [])
    numeric, cats = [], []
    for col in frame.columns:
        if col in declared or not pd.api.types.is_numeric_dtype(frame[col]):
            cats.append(col)
        else:
            numeric.append(col)
    return numeric, cats


def build_preprocessor(
    frame: pd.DataFrame,
    *,
    categorical: list[str] | None = None,
    scale: bool = True,
) -> ColumnTransformer:
    """Build an unfitted preprocessor for `frame`'s columns.

    Numeric columns: median imputation, optionally standardised.
    Categorical columns: most-frequent imputation then one-hot encoding, with
    categories unseen at training time ignored rather than raising.
    """
    numeric, cats = split_feature_types(frame, categorical)

    numeric_steps: list[tuple[str, object]] = [
        ("impute", SimpleImputer(strategy="median")),
    ]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric:
        transformers.append(("numeric", Pipeline(numeric_steps), numeric))
    if cats:
        transformers.append((
            "categorical",
            Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore",
                                         sparse_output=False,
                                         min_frequency=5)),
            ]),
            cats,
        ))
    if not transformers:
        raise ValueError("No usable feature columns to preprocess.")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def align_to_schema(
    row: dict,
    feature_names: tuple[str, ...] | list[str],
    reference: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build a single-row frame matching the training feature order exactly.

    Keys not in `feature_names` are ignored; features the caller omitted become
    NaN and are imputed by the fitted pipeline. `reference` (the training
    frame) is used only to copy dtypes, never values.
    """
    names = list(feature_names)
    data = {name: [row.get(name)] for name in names}
    frame = pd.DataFrame(data, columns=names)
    if reference is not None:
        for name in names:
            if name in reference.columns and pd.api.types.is_numeric_dtype(reference[name]):
                frame[name] = pd.to_numeric(frame[name], errors="coerce")
    return frame


def missing_features(row: dict, feature_names) -> list[str]:
    """Feature names the caller did not supply a value for."""
    return [
        name for name in feature_names
        if row.get(name) is None or (isinstance(row.get(name), str) and not row[name].strip())
    ]


def unexpected_features(row: dict, feature_names) -> list[str]:
    known = set(feature_names)
    return [k for k in row if k not in known]
