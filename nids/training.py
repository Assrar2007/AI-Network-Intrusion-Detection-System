"""Reproducible model training.

A `TrainingConfig` fully determines a run: the model, its hyper-parameters,
the split fractions and the random seed. Its `fingerprint` changes whenever
any of those change, which is what the UI uses to invalidate a cached model
instead of silently serving a stale one.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .preprocessing import build_preprocessor
from .splitting import SplitData

#: Models offered in the UI. Each entry is (label, factory, needs_scaling).
MODEL_CHOICES: dict[str, str] = {
    "random_forest": "Random forest",
    "logistic_regression": "Logistic regression",
    "decision_tree": "Decision tree",
    "hist_gradient_boosting": "Histogram gradient boosting",
    "majority_baseline": "Baseline: always predict the majority class",
    "stratified_baseline": "Baseline: random guess matching class frequencies",
}

BASELINE_MODELS = ("majority_baseline", "stratified_baseline")

#: Models whose inputs benefit from standardisation.
_NEEDS_SCALING = {"logistic_regression"}


@dataclass(frozen=True)
class TrainingConfig:
    """Everything that determines a training run."""

    model_key: str = "random_forest"
    n_estimators: int = 200
    max_depth: int | None = None
    min_samples_leaf: int = 1
    learning_rate: float = 0.1
    C: float = 1.0
    class_weight: str | None = "balanced"
    test_size: float = 0.2
    val_size: float = 0.2
    random_state: int = 42
    stratify: bool = True
    split_strategy: str = "random"
    split_column: str = ""
    dataset_name: str = ""
    dataset_rows: int = 0
    dataset_fingerprint: str = ""

    def fingerprint(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    @property
    def is_baseline(self) -> bool:
        return self.model_key in BASELINE_MODELS


def build_estimator(config: TrainingConfig):
    """Instantiate the bare estimator described by `config`."""
    key = config.model_key
    weight = config.class_weight if config.class_weight in ("balanced",) else None

    if key == "random_forest":
        return RandomForestClassifier(
            n_estimators=config.n_estimators,
            max_depth=config.max_depth,
            min_samples_leaf=config.min_samples_leaf,
            class_weight=weight,
            random_state=config.random_state,
            n_jobs=-1,
        )
    if key == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=config.max_depth,
            min_samples_leaf=config.min_samples_leaf,
            class_weight=weight,
            random_state=config.random_state,
        )
    if key == "logistic_regression":
        return LogisticRegression(
            C=config.C,
            class_weight=weight,
            max_iter=2000,
            random_state=config.random_state,
        )
    if key == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            learning_rate=config.learning_rate,
            max_depth=config.max_depth,
            min_samples_leaf=max(config.min_samples_leaf, 20),
            class_weight=weight,
            random_state=config.random_state,
        )
    if key == "majority_baseline":
        return DummyClassifier(strategy="most_frequent")
    if key == "stratified_baseline":
        return DummyClassifier(strategy="stratified",
                               random_state=config.random_state)
    raise KeyError(f"Unknown model_key {key!r}. Known: {sorted(MODEL_CHOICES)}")


def build_pipeline(
    split: SplitData,
    config: TrainingConfig,
    categorical: list[str] | None = None,
) -> Pipeline:
    """Preprocessor + estimator as a single unfitted pipeline."""
    preprocessor = build_preprocessor(
        split.X_train,
        categorical=categorical,
        scale=config.model_key in _NEEDS_SCALING,
    )
    return Pipeline([
        ("preprocess", preprocessor),
        ("model", build_estimator(config)),
    ])


@dataclass
class TrainedModel:
    """A fitted pipeline plus the provenance needed to report it honestly."""

    pipeline: Pipeline
    config: TrainingConfig
    feature_names: tuple[str, ...]
    categorical_features: tuple[str, ...]
    class_names: dict[int, str]
    train_seconds: float
    split_sizes: dict[str, int]
    stratified: bool
    dataset_name: str
    is_synthetic: bool
    fingerprint: str = field(default="")
    split_strategy: str = "random"
    split_column: str = ""
    split_notes: tuple[str, ...] = ()
    #: Integer class of the positive ("attack") class in binary problems.
    positive_class: int | None = 1
    #: Raw label value -> class, as validation mapped it.
    raw_label_mapping: dict[str, int] = field(default_factory=dict)
    dataset_fingerprint: str = ""
    #: Feature summaries learned from the training split only.
    feature_ranges: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.fingerprint:
            self.fingerprint = self.config.fingerprint()

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict(self._ordered(frame))

    @property
    def n_rows_used(self) -> int:
        return int(sum(self.split_sizes.values()))

    def positive_scores(self, frame: pd.DataFrame) -> np.ndarray | None:
        """Raw (uncalibrated) score for the positive class, binary only."""
        if self.positive_class is None or len(self.class_names) != 2:
            return None
        proba = self.predict_proba(frame)
        if proba is None:
            return None
        classes = list(getattr(self.pipeline[-1], "classes_", []))
        if self.positive_class not in classes:
            return None
        return proba[:, classes.index(self.positive_class)]

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray | None:
        if not hasattr(self.pipeline[-1], "predict_proba"):
            return None
        return self.pipeline.predict_proba(self._ordered(frame))

    def _ordered(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Reindex to the training feature order, failing loudly on a mismatch."""
        missing = [c for c in self.feature_names if c not in frame.columns]
        if missing:
            raise ValueError(
                "Input is missing feature column(s) the model was trained on: "
                + ", ".join(missing)
            )
        return frame.loc[:, list(self.feature_names)]

    def feature_importances(self) -> pd.DataFrame | None:
        """Importances in transformed-feature space, where the model exposes them."""
        model = self.pipeline[-1]
        importances = getattr(model, "feature_importances_", None)
        if importances is None:
            coef = getattr(model, "coef_", None)
            if coef is None:
                return None
            importances = np.abs(coef).mean(axis=0)
        try:
            names = list(self.pipeline[0].get_feature_names_out())
        except Exception:  # pragma: no cover - defensive
            names = [f"feature_{i}" for i in range(len(importances))]
        if len(names) != len(importances):  # pragma: no cover - defensive
            names = [f"feature_{i}" for i in range(len(importances))]
        return (
            pd.DataFrame({"feature": names, "importance": importances})
            .sort_values("importance", ascending=False, ignore_index=True)
        )


def train_model(
    split: SplitData,
    config: TrainingConfig,
    *,
    categorical: list[str] | None = None,
    class_names: dict[int, str] | None = None,
    dataset_name: str = "",
    is_synthetic: bool = False,
    positive_class: int | None = 1,
    raw_label_mapping: dict[str, int] | None = None,
) -> TrainedModel:
    """Fit the pipeline on the training split only."""
    from .diagnostics import feature_ranges
    pipeline = build_pipeline(split, config, categorical)
    started = time.perf_counter()
    pipeline.fit(split.X_train, split.y_train)
    elapsed = time.perf_counter() - started

    return TrainedModel(
        pipeline=pipeline,
        config=config,
        feature_names=split.feature_names,
        categorical_features=tuple(categorical or ()),
        class_names=class_names or {0: "benign", 1: "attack"},
        train_seconds=elapsed,
        split_sizes=split.sizes,
        stratified=split.stratified,
        dataset_name=dataset_name or config.dataset_name,
        is_synthetic=is_synthetic,
        split_strategy=split.strategy,
        split_column=split.split_column,
        split_notes=split.notes,
        positive_class=positive_class if len(class_names or {0: 0, 1: 1}) == 2 else None,
        raw_label_mapping=dict(raw_label_mapping or {}),
        dataset_fingerprint=config.dataset_fingerprint,
        feature_ranges=feature_ranges(split.X_train, categorical or ()),
    )


def train_baselines(
    split: SplitData,
    config: TrainingConfig,
    *,
    categorical: list[str] | None = None,
    class_names: dict[int, str] | None = None,
    dataset_name: str = "",
    is_synthetic: bool = False,
    **kwargs,
) -> dict[str, TrainedModel]:
    """Fit the trivial baselines any real result has to beat."""
    from dataclasses import replace
    out: dict[str, TrainedModel] = {}
    for key in BASELINE_MODELS:
        out[key] = train_model(
            split,
            replace(config, model_key=key),
            categorical=categorical,
            class_names=class_names,
            dataset_name=dataset_name,
            is_synthetic=is_synthetic,
            **kwargs,
        )
    return out


def config_summary(config: TrainingConfig) -> dict[str, Any]:
    """A flat, display-ready view of the settings that produced a run."""
    data = asdict(config)
    data["model"] = MODEL_CHOICES.get(config.model_key, config.model_key)
    data["fingerprint"] = config.fingerprint()
    return data
