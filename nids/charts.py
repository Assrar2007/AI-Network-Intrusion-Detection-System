"""Altair chart builders.

Charts are built here rather than in the app module so they can be unit
tested and reused. Every chart carries an explicit title and axis labels.
"""

from __future__ import annotations

import altair as alt
import pandas as pd

ATTACK_COLOR = "#c0392b"
BENIGN_COLOR = "#2c7fb8"
_SCHEME = alt.Scale(range=[BENIGN_COLOR, ATTACK_COLOR, "#7b3294", "#1b7837",
                           "#d95f02", "#666666"])


def class_balance_chart(frame: pd.DataFrame, title: str = "Class balance") -> alt.Chart:
    return (
        alt.Chart(frame, title=title)
        .mark_bar()
        .encode(
            x=alt.X("count:Q", title="Rows"),
            y=alt.Y("class:N", title="Class", sort="-x"),
            color=alt.Color("class:N", scale=_SCHEME, legend=None),
            tooltip=["class", "count", alt.Tooltip("share:Q", format=".2%")],
        )
        .properties(height=alt.Step(34))
    )


def feature_distribution_chart(
    frame: pd.DataFrame, feature: str, label_column: str = "label_name",
    bins: int = 40,
) -> alt.Chart:
    return (
        alt.Chart(frame, title=f"Distribution of {feature} by class")
        .mark_bar(opacity=0.65)
        .encode(
            x=alt.X(f"{feature}:Q", bin=alt.Bin(maxbins=bins), title=feature),
            y=alt.Y("count()", stack=None, title="Rows"),
            color=alt.Color(f"{label_column}:N", scale=_SCHEME, title="Class"),
            tooltip=[alt.Tooltip("count()", title="Rows")],
        )
        .properties(height=260)
    )


def box_by_class_chart(
    frame: pd.DataFrame, feature: str, label_column: str = "label_name"
) -> alt.Chart:
    return (
        alt.Chart(frame, title=f"{feature} by class")
        .mark_boxplot(extent="min-max")
        .encode(
            x=alt.X(f"{label_column}:N", title="Class"),
            y=alt.Y(f"{feature}:Q", title=feature),
            color=alt.Color(f"{label_column}:N", scale=_SCHEME, legend=None),
        )
        .properties(height=280)
    )


def correlation_chart(frame: pd.DataFrame, columns: list[str]) -> alt.Chart:
    corr = frame[columns].corr(numeric_only=True).reset_index().melt(
        id_vars="index", var_name="feature_y", value_name="correlation"
    ).rename(columns={"index": "feature_x"})
    return (
        alt.Chart(corr, title="Pearson correlation between numeric features")
        .mark_rect()
        .encode(
            x=alt.X("feature_x:N", title=None, axis=alt.Axis(labelAngle=-45)),
            y=alt.Y("feature_y:N", title=None),
            color=alt.Color("correlation:Q",
                            scale=alt.Scale(scheme="redblue", domain=[-1, 1]),
                            title="r"),
            tooltip=["feature_x", "feature_y",
                     alt.Tooltip("correlation:Q", format=".2f")],
        )
        .properties(height=min(28 * len(columns) + 40, 520))
    )


def confusion_chart(confusion: pd.DataFrame, title: str) -> alt.Chart:
    long = confusion.reset_index().melt(
        id_vars="actual", var_name="predicted", value_name="count"
    )
    # Keep the matrix in the dataframe's own class order, so the caption
    # about which corner holds which error stays true. Altair would otherwise
    # sort the axes alphabetically.
    order = list(confusion.index)
    base = alt.Chart(long, title=title).encode(
        x=alt.X("predicted:N", title="Predicted class", sort=order),
        y=alt.Y("actual:N", title="Actual class", sort=order),
    )
    heat = base.mark_rect().encode(
        color=alt.Color("count:Q", scale=alt.Scale(scheme="blues"),
                        title="Rows"),
        tooltip=["actual", "predicted", "count"],
    )
    n = len(order)
    # Many classes: give each cell a fixed step and shrink the numbers, so the
    # matrix grows instead of the labels colliding.
    font = 15 if n <= 4 else (11 if n <= 12 else 8)
    text = base.mark_text(fontSize=font, fontWeight="bold").encode(
        text=alt.Text("count:Q", format=","),
        color=alt.condition("datum.count > 0", alt.value("#111"), alt.value("#999")),
    )
    height = 240 if n <= 6 else alt.Step(26 if n <= 20 else 18)
    return (heat + text).properties(height=height)


def roc_chart(curve: pd.DataFrame, auc: float) -> alt.Chart:
    line = (
        alt.Chart(curve, title=f"ROC curve (AUC = {auc:.3f})")
        .mark_line(color=ATTACK_COLOR)
        .encode(
            x=alt.X("fpr:Q", title="False positive rate", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("tpr:Q", title="True positive rate (recall)",
                    scale=alt.Scale(domain=[0, 1])),
            tooltip=[alt.Tooltip("fpr:Q", format=".3f"),
                     alt.Tooltip("tpr:Q", format=".3f")],
        )
    )
    diagonal = (
        alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]}))
        .mark_line(strokeDash=[4, 4], color="#888")
        .encode(x="x:Q", y="y:Q")
    )
    return (line + diagonal).properties(height=300)


def pr_chart(curve: pd.DataFrame, ap: float, base_rate: float) -> alt.Chart:
    line = (
        alt.Chart(curve, title=f"Precision-recall curve (AP = {ap:.3f})")
        .mark_line(color=ATTACK_COLOR)
        .encode(
            x=alt.X("recall:Q", title="Recall", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("precision:Q", title="Precision", scale=alt.Scale(domain=[0, 1])),
            tooltip=[alt.Tooltip("recall:Q", format=".3f"),
                     alt.Tooltip("precision:Q", format=".3f")],
        )
    )
    chance = (
        alt.Chart(pd.DataFrame({"y": [base_rate]}))
        .mark_rule(strokeDash=[4, 4], color="#888")
        .encode(y="y:Q")
    )
    return (line + chance).properties(height=300)


def importance_chart(frame: pd.DataFrame, top_n: int = 15) -> alt.Chart:
    top = frame.head(top_n)
    return (
        alt.Chart(top, title=f"Top {len(top)} features by model importance")
        .mark_bar(color=BENIGN_COLOR)
        .encode(
            x=alt.X("importance:Q", title="Importance (relative)"),
            y=alt.Y("feature:N", sort="-x", title=None),
            tooltip=["feature", alt.Tooltip("importance:Q", format=".4f")],
        )
        .properties(height=alt.Step(22))
    )


def threshold_chart(frame: pd.DataFrame) -> alt.Chart:
    long = frame.melt(
        id_vars="threshold", value_vars=["precision", "recall", "f1"],
        var_name="metric", value_name="value",
    )
    return (
        alt.Chart(long, title="Precision, recall and F1 across decision thresholds")
        .mark_line(point=True)
        .encode(
            x=alt.X("threshold:Q", title="Decision threshold for 'attack'"),
            y=alt.Y("value:Q", title="Score", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("metric:N", scale=_SCHEME, title="Metric"),
            tooltip=["threshold", "metric", alt.Tooltip("value:Q", format=".3f")],
        )
        .properties(height=300)
    )


def comparison_chart(frame: pd.DataFrame, metric: str = "f1") -> alt.Chart:
    return (
        alt.Chart(frame, title=f"{metric} by model (same dataset and split)")
        .mark_bar()
        .encode(
            x=alt.X(f"{metric}:Q", title=metric, scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("model:N", sort="-x", title=None),
            color=alt.Color("model:N", scale=_SCHEME, legend=None),
            tooltip=["model", alt.Tooltip(f"{metric}:Q", format=".3f")],
        )
        .properties(height=alt.Step(30))
    )


def reliability_chart(table: pd.DataFrame) -> alt.Chart:
    """Mean raw score vs observed positive rate per score bin."""
    points = (
        alt.Chart(table, title="Reliability of raw scores (diagonal = calibrated)")
        .mark_line(point=True, color=ATTACK_COLOR)
        .encode(
            x=alt.X("mean_score:Q", title="Mean raw score in bin",
                    scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("observed_rate:Q", title="Observed attack rate",
                    scale=alt.Scale(domain=[0, 1])),
            tooltip=[alt.Tooltip("mean_score:Q", format=".3f"),
                     alt.Tooltip("observed_rate:Q", format=".3f"), "rows"],
        )
    )
    diagonal = (
        alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]}))
        .mark_line(strokeDash=[4, 4], color="#888")
        .encode(x="x:Q", y="y:Q")
    )
    return (points + diagonal).properties(height=300)
