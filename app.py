"""AI Network Intrusion Detection System - educational Streamlit application.

WHAT THIS IS: an offline workbench for training and evaluating classifiers on
labelled network-flow CSV files, plus a clearly-labelled synthetic dataset for
exploring the workflow without data.

WHAT THIS IS NOT: a network monitor. It captures no packets, watches no
interface and sees no live traffic. Nothing in it has been validated for
operational security use.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from nids import charts, export
from nids.data import SYNTHETIC_DATASET_NAME, load_synthetic, load_upload
from nids.diagnostics import (
    check_row_against_ranges,
    cross_split_overlap,
    duplicate_report,
    familiarity_verdict,
    frame_fingerprint,
)
from nids.evaluation import (
    METRIC_GLOSSARY,
    calibration_check,
    comparison_table,
    evaluate_model,
    threshold_table,
)
from nids.preprocessing import align_to_schema
from nids.resampling import repeated_evaluation
from nids.schema import (
    GROUP_CANDIDATES,
    SCHEMAS,
    TIME_CANDIDATES,
    get_schema,
    is_benign,
    normalise_name,
)
from nids.splitting import class_balance, split_dataset
from nids.training import (
    MODEL_CHOICES,
    BASELINE_MODELS,
    TrainingConfig,
    train_baselines,
    train_model,
)
from nids.validation import MAX_FILE_BYTES, MAX_ROWS, check_file_size, validate_dataframe

st.set_page_config(
    page_title="Network flow classifier (educational)",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = (
    "Overview",
    "1. Data",
    "2. Explore",
    "3. Train & evaluate",
    "4. Analyse a flow",
    "5. Export",
    "About & limitations",
)

SYNTHETIC_BANNER = (
    "**You are using the synthetic demo dataset.** These rows were generated "
    "from hand-written probability distributions. They are not captured "
    "traffic, and no score measured on them says anything about real-world "
    "intrusion detection."
)

NOT_A_MONITOR = (
    "This application does not capture packets or monitor any network. It "
    "reads rows from a CSV file you provide."
)


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

def init_state() -> None:
    defaults = {
        "loaded": None,        # LoadedData
        "clean": None,         # cleaned DataFrame (features + label)
        "report": None,        # ValidationReport
        "data_key": None,      # invalidation key for the dataset
        "model": None,         # TrainedModel
        "model_key": None,     # (data_key, config fingerprint)
        "results": [],         # list[EvaluationResult]
        "baselines": {},
        "baseline_results": [],   # list[EvaluationResult], same split as results
        "resampling": None,       # ResamplingResult
        "calibration": None,      # CalibrationCheck
        "overlap": {},            # rows of val/test whose features occur in train
        "diagnostics": None,      # (data_key, DuplicateReport)
        "runs_on_data": 0,        # trainings on the current dataset
        "upload_cache": None,     # (cache_key, LoadedData) for the last parse
        "data_fingerprint": "",   # content hash of the cleaned table
        "split": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def clear_model() -> None:
    st.session_state.update(model=None, model_key=None, results=[],
                            baselines={}, baseline_results=[], resampling=None,
                            calibration=None, overlap={}, split=None)


def set_dataset(loaded, clean, report, data_key) -> None:
    st.session_state.update(loaded=loaded, clean=clean, report=report,
                            data_key=data_key, diagnostics=None,
                            runs_on_data=0,
                            data_fingerprint=frame_fingerprint(clean))
    clear_model()


def safe_error(prefix: str, exc: Exception) -> None:
    """Show a failure without echoing exception text, which can quote rows."""
    st.error(f"{prefix} ({type(exc).__name__}). Check the settings and the "
             "file, then try again.")


@st.cache_data(show_spinner=False)
def cached_synthetic(n_samples: int, attack_fraction: float,
                     difficulty: float, seed: int):
    data = load_synthetic(n_samples=n_samples, attack_fraction=attack_fraction,
                          difficulty=difficulty, random_state=seed)
    return data.frame


def current_config() -> TrainingConfig | None:
    return st.session_state.model.config if st.session_state.model else None


def model_is_stale(config: TrainingConfig) -> bool:
    """True when the cached model no longer matches the data or the settings."""
    if st.session_state.model is None:
        return True
    return st.session_state.model_key != (st.session_state.data_key,
                                          config.fingerprint())


def label_names() -> dict[int, str]:
    report = st.session_state.report
    if report and report.label_mapping:
        return {v: k for k, v in report.label_mapping.items()}
    return {0: "benign", 1: "attack"}


def require_data() -> bool:
    if st.session_state.clean is None:
        st.info("No dataset loaded yet. Open **1. Data** to load the synthetic "
                "demo set or upload a CSV file.")
        return False
    return True


def require_model() -> bool:
    if st.session_state.model is None:
        st.info("No model has been trained yet. Open **3. Train & evaluate**.")
        return False
    return True


def synthetic_notice(container=st) -> None:
    loaded = st.session_state.loaded
    if loaded is not None and loaded.is_synthetic:
        container.warning(SYNTHETIC_BANNER)


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

def page_overview() -> None:
    st.title("Network flow classifier")
    st.caption("An educational, offline machine-learning workbench for "
               "labelled network-flow data.")

    # Amber, not red: this is a standing disclaimer, not a failure. Red read
    # as "something went wrong" to the first person who opened the deployed
    # app. The wording is unchanged.
    st.warning(
        "**Not a network monitor, not a security product.** " + NOT_A_MONITOR
        + " Its predictions are statistical guesses that can be wrong in both "
        "directions and must be reviewed by a qualified analyst before anyone "
        "acts on them. Nothing here has been validated against operational "
        "traffic."
    )

    loaded = st.session_state.loaded
    report = st.session_state.report
    model = st.session_state.model

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Dataset", "loaded" if loaded else "none",
                help="Load data on the Data page.")
    col2.metric("Usable rows", f"{report.n_rows_out:,}" if report else "-")
    col3.metric("Features", f"{report.n_features}" if report else "-")
    col4.metric("Model", MODEL_CHOICES.get(model.config.model_key, "-")
                if model else "not trained")

    if loaded is None:
        st.subheader("Start here")
        st.markdown(
            "1. **Data** - load the synthetic demo set, or upload a labelled "
            "flow CSV.\n"
            "2. **Explore** - look at class balance and feature distributions.\n"
            "3. **Train & evaluate** - fit a model on a training split and "
            "score it against held-out data and trivial baselines.\n"
            "4. **Analyse a flow** - score one hand-entered flow record.\n"
            "5. **Export** - download metrics and predictions."
        )
        return

    synthetic_notice()
    st.subheader(f"Dataset: {loaded.source_name}")
    st.caption(f"Matched schema: {loaded.schema.title}")

    left, right = st.columns([1, 1])
    with left:
        balance = pd.DataFrame({
            "class": list(report.class_counts),
            "count": list(report.class_counts.values()),
        })
        balance["share"] = balance["count"] / balance["count"].sum()
        st.altair_chart(charts.class_balance_chart(balance), width="stretch")
    with right:
        st.markdown("**Cleaning applied when the file was loaded**")
        st.markdown(
            f"- Rows read: {report.n_rows_in:,}\n"
            f"- Rows kept: {report.n_rows_out:,}\n"
            f"- Exact duplicates removed: {report.n_duplicates_removed:,}\n"
            f"- Rows dropped for a missing label: "
            f"{report.n_rows_dropped_missing_label:,}\n"
            f"- Missing or infinite numeric cells: {report.n_nonfinite_cells:,} "
            "(imputed later, from the training split only)"
        )

    if model is not None:
        st.subheader("Current model")
        st.markdown(
            f"- {MODEL_CHOICES.get(model.config.model_key)} trained in "
            f"{model.train_seconds:.2f}s on "
            f"{model.split_sizes['train']:,} rows\n"
            f"- Split: {model.split_sizes} "
            f"({'stratified' if model.stratified else 'not stratified'})\n"
            f"- Settings fingerprint `{model.fingerprint}`, seed "
            f"{model.config.random_state}"
        )
        if st.session_state.results:
            st.dataframe(comparison_table(st.session_state.results),
                         hide_index=True, width="stretch")

    with st.expander("What is and is not claimed here", expanded=False):
        st.markdown(
            "- Results describe **one dataset and one split**. They do not "
            "transfer to another network, time period or attack family.\n"
            "- The synthetic dataset is invented. It demonstrates the "
            "workflow; it benchmarks nothing.\n"
            "- A model trained on an uploaded dataset is an **offline "
            "evaluation** on that file, not a deployed detector.\n"
            "- No genuine live traffic source is integrated. If one ever is, "
            "it will be labelled separately from both of the above."
        )


def page_data() -> None:
    st.title("1. Data")
    st.caption(NOT_A_MONITOR)

    st.info(
        "**What happens to your file.** It is parsed in memory, in this "
        "session only. It is never written to disk by this app and never sent "
        "anywhere else. It is discarded when the session ends. Data leaves "
        "only through a download button you click on the Export page. Avoid "
        "uploading files containing payload contents, credentials or personal "
        "data - this tool needs flow statistics, not packet contents."
    )

    tab_demo, tab_upload = st.tabs(["Synthetic demo data", "Upload a CSV"])

    with tab_demo:
        st.warning(SYNTHETIC_BANNER)
        c1, c2, c3, c4 = st.columns(4)
        n_samples = c1.number_input("Rows", 500, 100_000, 6000, step=500)
        attack_fraction = c2.slider("Attack share", 0.02, 0.5, 0.25, 0.01)
        difficulty = c3.slider("Overlap between classes", 0.0, 4.0, 1.5, 0.1,
                               help="Higher values add noise, making the two "
                                    "classes harder to separate. Low values "
                                    "produce flatteringly high scores.")
        seed = c4.number_input("Random seed", 0, 10_000, 42)

        if st.button("Generate synthetic dataset", type="primary"):
            with st.spinner("Generating..."):
                frame = cached_synthetic(int(n_samples), float(attack_fraction),
                                         float(difficulty), int(seed))
                schema = get_schema("generic")
                clean, report = validate_dataframe(frame, schema)
            if clean is None:
                for issue in report.errors:
                    st.error(issue.message)
            else:
                from nids.data import LoadedData
                loaded = LoadedData(frame, SYNTHETIC_DATASET_NAME, schema, True)
                key = f"synthetic::{n_samples}:{attack_fraction}:{difficulty}:{seed}"
                set_dataset(loaded, clean, report, key)
                st.success(f"Generated {len(clean):,} synthetic rows. "
                           "Any previously trained model was discarded.")

    with tab_upload:
        schema_key = st.selectbox(
            "Expected schema",
            options=list(SCHEMAS),
            format_func=lambda k: SCHEMAS[k].title,
            index=list(SCHEMAS).index("generic"),
        )
        schema = get_schema(schema_key)
        st.caption(schema.description)
        if schema.required_features:
            st.caption("Required columns (names are matched case- and "
                       "punctuation-insensitively): "
                       + ", ".join(schema.required_columns()))
        if schema.reference:
            st.caption(f"Reference: {schema.reference}")

        c1, c2, c3 = st.columns(3)
        label_column = c1.text_input("Label column", value=schema.label_column)
        binary = c2.toggle("Map labels to benign / attack", value=True,
                           help="Off keeps every distinct label as its own "
                                "class (multi-class).")
        headerless = c3.toggle("File has no header row (NSL-KDD)",
                               value=False,
                               disabled=schema_key != "nslkdd")
        exclude_ids = st.toggle(
            "Keep identifier columns (IPs, flow IDs, timestamps) out of the "
            "features", value=True,
            help="Recommended. Identifiers let a model memorise hosts or times "
                 "instead of learning flow behaviour. They stay available for "
                 "group- and time-aware splits.",
        )

        upload = st.file_uploader(
            f"Labelled flow CSV (max {MAX_FILE_BYTES // 1_000_000} MB, "
            f"{MAX_ROWS:,} rows)",
            type=["csv", "txt"],
            accept_multiple_files=False,
        )

        if upload is not None:
            raw = upload.getvalue()
            size_issue = check_file_size(len(raw))
            if size_issue is not None:
                st.error(size_issue.message)
                return
            parse_key = (getattr(upload, "file_id", upload.name), len(raw),
                         schema_key, headerless)
            try:
                cached = st.session_state.upload_cache
                if cached and cached[0] == parse_key:
                    loaded = cached[1]
                else:
                    with st.spinner("Parsing..."):
                        loaded = load_upload(raw, source_name=upload.name,
                                             schema_key=schema_key,
                                             headerless_nslkdd=headerless)
                    st.session_state.upload_cache = (parse_key, loaded)

                benign_choice = None
                norm_cols = {normalise_name(c): c for c in loaded.frame.columns}
                label_src = norm_cols.get(normalise_name(label_column))
                if binary and label_src is not None:
                    raw_labels = (loaded.frame[label_src].dropna().astype(str)
                                  .str.strip().value_counts())
                    if len(raw_labels) <= 200:
                        defaults = [v for v in raw_labels.index
                                    if is_benign(v, schema)]
                        benign_choice = st.multiselect(
                            "Raw label values that mean benign (class 0)",
                            list(raw_labels.index), default=defaults,
                            format_func=lambda v: f"{v} ({raw_labels[v]:,} rows)",
                            help="Every other value becomes 'attack' (class 1), "
                                 "the positive class for precision, recall and "
                                 "threshold analysis. Defaults come from the "
                                 "schema's documented benign labels.",
                        )
                        if not benign_choice:
                            st.error("Select at least one benign label value.")
                            return
                with st.spinner("Validating..."):
                    clean, report = validate_dataframe(
                        loaded.frame, schema,
                        label_column=label_column, binary_labels=binary,
                        benign_values=benign_choice,
                        exclude_identifiers=exclude_ids,
                    )
            except UnicodeDecodeError:
                st.error("That file is not readable as text. Upload a CSV, not "
                         "a compressed archive or a packet capture.")
                return
            except pd.errors.EmptyDataError:
                st.error("The file is empty.")
                return
            except pd.errors.ParserError:
                st.error("The file could not be parsed as CSV: rows have "
                         "inconsistent numbers of fields, or the delimiter is "
                         "not a comma.")
                return
            except Exception as exc:  # pragma: no cover - surfaced to the UI
                safe_error("Could not read the file", exc)
                return

            for issue in report.errors:
                st.error(issue.message)
            for issue in report.warnings:
                st.warning(issue.message)
            for issue in report.issues:
                if issue.severity == "info":
                    st.info(issue.message)

            if clean is None:
                st.caption("Nothing was loaded. Fix the errors above and "
                           "upload again.")
            else:
                key = (f"upload::{upload.name}:{len(raw)}:{label_column}:{binary}"
                       f":{sorted(benign_choice or [])}:{exclude_ids}:{headerless}")
                if key != st.session_state.data_key:
                    set_dataset(loaded, clean, report, key)
                st.success(
                    f"Loaded {report.n_rows_out:,} usable rows and "
                    f"{report.n_features} features from {upload.name}."
                )
                st.dataframe(clean.head(20), hide_index=True, width="stretch")


def page_explore() -> None:
    st.title("2. Explore")
    if not require_data():
        return
    synthetic_notice()

    clean = st.session_state.clean
    report = st.session_state.report
    names = label_names()
    display = clean.copy()
    display["label_name"] = display["label"].map(names)

    st.subheader("Class balance")
    balance = class_balance(clean["label"], names)
    c1, c2 = st.columns([2, 1])
    c1.altair_chart(charts.class_balance_chart(balance), width="stretch")
    c2.dataframe(balance, hide_index=True, width="stretch")
    minority = balance["share"].min()
    if minority < 0.2:
        c2.warning(f"The smallest class is {minority:.1%} of the data. Judge "
                   "models by recall and PR-AUC, not accuracy.")

    st.subheader("Labels and data quality")
    with st.expander("How raw labels were mapped", expanded=False):
        if report.raw_label_mapping:
            st.dataframe(pd.DataFrame({
                "raw label": list(report.raw_label_mapping),
                "class": [names.get(v, v) for v in report.raw_label_mapping.values()],
                "rows in file": [report.raw_label_counts.get(k, 0)
                                 for k in report.raw_label_mapping],
            }), hide_index=True, width="stretch")
        if report.positive_class_name:
            st.caption(f"Positive class for precision, recall and thresholds: "
                       f"**{report.positive_class_name}**.")
        else:
            st.caption("Multi-class labels: no single positive class; metrics "
                       "are macro-averaged.")
    if report.metadata_columns:
        st.caption("Identifier/annotation columns kept out of the features: "
                   + ", ".join(report.metadata_columns))
    for leak in report.suspected_label_leaks[:1]:
        st.warning("Possible label leak: "
                   + ", ".join(report.suspected_label_leaks)
                   + " alone determine(s) the label exactly.")

    cached = st.session_state.diagnostics
    if cached is None or cached[0] != st.session_state.data_key:
        if st.button("Run duplicate diagnostics",
                     help="Read-only: counts duplicate, near-duplicate and "
                          "conflicting-label rows. Nothing is removed."):
            with st.spinner("Checking duplicates..."):
                dup = duplicate_report(clean)
            st.session_state.diagnostics = (st.session_state.data_key, dup)
            cached = st.session_state.diagnostics
    if cached is not None and cached[0] == st.session_state.data_key:
        dup = cached[1]
        d1, d2, d3 = st.columns(3)
        d1.metric("Exact duplicate feature rows", f"{dup.exact_feature_duplicates:,}",
                  help="After the exact-row de-duplication done at load time, "
                       "these remain only if labels differ.")
        d2.metric("Conflicting-label rows", f"{dup.conflicting_label_rows:,}",
                  help="Identical features, different labels.")
        d3.metric(f"Near-duplicates ({dup.near_duplicate_digits} sig. digits)",
                  f"{dup.near_duplicate_rows:,}",
                  help="Rows identical once numeric features are rounded. A "
                       "hint that random splits put near-copies on both sides.")
        for note in dup.notes:
            st.warning(note)
        st.caption("Diagnostics only - the dataset was not changed.")

    numeric = [
        c for c in report.feature_names
        if c not in report.categorical_features
        and pd.api.types.is_numeric_dtype(clean[c])
    ]

    st.subheader("Feature summary")
    if numeric:
        summary = clean[numeric].describe().T
        summary["missing"] = clean[numeric].isna().sum()
        st.dataframe(summary.round(3), width="stretch")
    if report.categorical_features:
        st.caption("Categorical features: "
                   + ", ".join(report.categorical_features))

    if numeric:
        st.subheader("Distributions by class")
        feature = st.selectbox("Feature", numeric)
        log_scale = st.toggle("Clip to the 1st-99th percentile", value=True,
                              help="Flow features are heavy-tailed; clipping "
                                   "keeps the chart readable. The model still "
                                   "sees the full values.")
        plot_frame = display[[feature, "label_name"]].dropna()
        if log_scale and len(plot_frame) > 20:
            low, high = plot_frame[feature].quantile([0.01, 0.99])
            if high > low:
                plot_frame = plot_frame[plot_frame[feature].between(low, high)]
        left, right = st.columns(2)
        left.altair_chart(
            charts.feature_distribution_chart(plot_frame, feature), width="stretch")
        right.altair_chart(
            charts.box_by_class_chart(plot_frame, feature), width="stretch")

        if len(numeric) >= 2:
            st.subheader("Feature correlation")
            chosen = st.multiselect("Features to compare", numeric,
                                    default=numeric[:10])
            if len(chosen) >= 2:
                st.altair_chart(charts.correlation_chart(clean, chosen),
                                width="stretch")
                st.caption("Strongly correlated features are redundant; some "
                           "are also leakage, if one encodes the label.")


def page_train() -> None:
    st.title("3. Train & evaluate")
    if not require_data():
        return
    synthetic_notice()

    report = st.session_state.report
    clean = st.session_state.clean

    with st.form("training_settings"):
        st.subheader("Settings")
        c1, c2, c3 = st.columns(3)
        model_key = c1.selectbox(
            "Model",
            [k for k in MODEL_CHOICES if k not in BASELINE_MODELS],
            format_func=lambda k: MODEL_CHOICES[k],
        )
        seed = c2.number_input("Random seed", 0, 10_000, 42,
                               help="Fixing the seed makes the split and the "
                                    "fit reproducible.")
        class_weight = c3.selectbox(
            "Class weighting", ["balanced", "none"],
            help="'balanced' re-weights classes by inverse frequency, which "
                 "usually raises recall on rare attacks at some cost to "
                 "precision.",
        )

        c4, c5, c6 = st.columns(3)
        test_size = c4.slider("Test share", 0.1, 0.4, 0.2, 0.05,
                              help="Held back entirely until the final "
                                   "evaluation.")
        val_size = c5.slider("Validation share (of the remainder)",
                             0.0, 0.4, 0.2, 0.05,
                             help="Use this split while comparing settings, "
                                  "so the test split stays untouched.")
        stratify = c6.toggle("Stratify the split", value=True,
                             help="Applies to the random strategy only.")

        meta_cols = report.metadata_columns if report.metadata is not None else []
        group_opts = [c for c in meta_cols if c in GROUP_CANDIDATES]
        time_opts = [c for c in meta_cols if c in TIME_CANDIDATES]
        strategies = ["random"] + (["group"] if group_opts else []) + (
            ["time"] if time_opts else [])
        s1, s2 = st.columns(2)
        strategy = s1.radio(
            "Split strategy", strategies, horizontal=True,
            format_func={"random": "Random", "group": "By group (host / flow)",
                         "time": "By time (latest rows held out)"}.get,
            help="Group and time splits are offered only when the file has a "
                 "matching identifier column. Random splits overstate scores "
                 "when related flows from one host or session land on both "
                 "sides.",
        )
        split_column = ""
        if strategy == "group":
            split_column = s2.selectbox("Group column", group_opts)
        elif strategy == "time":
            split_column = s2.selectbox("Time column", time_opts)
        elif len(strategies) == 1:
            s2.caption("Group- and time-aware splits need an IP, flow-ID or "
                       "timestamp column in the file; none was found.")

        st.markdown("**Model hyper-parameters**")
        h1, h2, h3, h4 = st.columns(4)
        n_estimators = h1.slider("Trees / iterations", 10, 500, 200, 10)
        depth_choice = h2.slider("Max depth (0 = unlimited)", 0, 40, 0)
        min_samples_leaf = h3.slider("Min samples per leaf", 1, 50, 1)
        learning_rate = h4.slider("Learning rate (boosting)", 0.01, 0.5, 0.1,
                                  0.01)
        reg_c = st.slider("Inverse regularisation C (logistic regression)",
                          0.01, 10.0, 1.0, 0.01)
        compare_baselines = st.toggle(
            "Also fit trivial baselines for comparison", value=True,
            help="A majority-class predictor and a frequency-matched random "
                 "guess. Any model that fails to beat these has learned "
                 "nothing.",
        )
        r1, r2 = st.columns(2)
        run_resampling = r1.toggle(
            "Repeated resampling on development rows", value=True,
            help="Refits the model and baselines on several folds of the "
                 "train+validation rows (never the test split) to show how "
                 "much the scores move. Multiplies training time by roughly "
                 "the number of folds.",
        )
        n_repeats = r2.slider("Repeats of 5-fold", 1, 3, 1,
                              help="Time splits always use a single "
                                   "forward-chaining pass.")
        submitted = st.form_submit_button("Train model", type="primary")

    config = TrainingConfig(
        model_key=model_key,
        n_estimators=int(n_estimators),
        max_depth=None if depth_choice == 0 else int(depth_choice),
        min_samples_leaf=int(min_samples_leaf),
        learning_rate=float(learning_rate),
        C=float(reg_c),
        class_weight=None if class_weight == "none" else "balanced",
        test_size=float(test_size),
        val_size=float(val_size),
        random_state=int(seed),
        stratify=bool(stratify),
        split_strategy=strategy,
        split_column=split_column,
        dataset_name=st.session_state.loaded.source_name,
        dataset_rows=len(clean),
        dataset_fingerprint=st.session_state.data_fingerprint,
    )

    if st.session_state.model is not None and model_is_stale(config):
        st.warning("The data or the settings changed since the last run. The "
                   "results below are from the previous settings - retrain to "
                   "refresh them.")

    if submitted:
        split_values = None
        if strategy != "random":
            split_values = report.metadata[split_column]
        try:
            progress = st.progress(0.0, text="Splitting...")
            split = split_dataset(
                clean,
                test_size=config.test_size,
                val_size=config.val_size,
                random_state=config.random_state,
                stratify=config.stratify,
                strategy=strategy,
                split_values=split_values,
                split_column=split_column,
            )
            names = label_names()
            # Only binary benign/attack mapping defines a positive class. Two
            # labels in multi-class mode are ordered alphabetically, so class
            # 1 there is not necessarily the attack class.
            positive = 1 if report.positive_class_name else None
            common = dict(
                categorical=report.categorical_features,
                class_names=names,
                dataset_name=st.session_state.loaded.source_name,
                is_synthetic=st.session_state.loaded.is_synthetic,
                positive_class=positive,
                raw_label_mapping=report.raw_label_mapping,
            )
            progress.progress(0.15, text="Fitting the model...")
            model = train_model(split, config, **common)
            results = []
            if len(split.X_val):
                results.append(evaluate_model(model, split.X_val, split.y_val,
                                              split_name="validation"))
            results.append(evaluate_model(model, split.X_test, split.y_test,
                                          split_name="test"))
            baselines, baseline_results = {}, []
            if compare_baselines:
                progress.progress(0.35, text="Fitting baselines on the same split...")
                baselines = train_baselines(split, config, **common)
                for b in baselines.values():
                    if len(split.X_val):
                        baseline_results.append(evaluate_model(
                            b, split.X_val, split.y_val, split_name="validation"))
                    baseline_results.append(evaluate_model(
                        b, split.X_test, split.y_test, split_name="test"))

            calibration = None
            if positive is not None:
                cal_name = "validation" if len(split.X_val) else "test"
                X_cal = split.X_val if len(split.X_val) else split.X_test
                y_cal = split.y_val if len(split.y_val) else split.y_test
                score = model.positive_scores(X_cal)
                if score is not None:
                    calibration = calibration_check(
                        y_cal, score, positive_class=positive,
                        split_name=cal_name)

            overlap = {
                "validation": cross_split_overlap(split.X_train, split.X_val),
                "test": cross_split_overlap(split.X_train, split.X_test),
            }

            resampling = None
            if run_resampling:
                progress.progress(0.5, text="Repeated resampling on development rows...")
                try:
                    resampling = repeated_evaluation(
                        split, config,
                        categorical=report.categorical_features,
                        class_names=names,
                        positive_class=positive if positive is not None else 1,
                        group_values=split_values if strategy == "group" else None,
                        n_repeats=int(n_repeats),
                        include_baselines=compare_baselines,
                    )
                except ValueError as exc:
                    st.warning(f"Repeated resampling was skipped: {exc}")
            progress.progress(1.0, text="Done.")
            progress.empty()
        except ValueError as exc:
            # Our own ValueErrors describe settings, never row contents.
            st.error(f"Training could not run: {exc}")
            return
        except Exception as exc:
            safe_error("Training failed", exc)
            return

        st.session_state.update(
            model=model, split=split, results=results, baselines=baselines,
            baseline_results=baseline_results, calibration=calibration,
            resampling=resampling, overlap=overlap,
            model_key=(st.session_state.data_key, config.fingerprint()),
            runs_on_data=st.session_state.runs_on_data + 1,
        )
        st.success(f"Trained in {model.train_seconds:.2f}s. "
                   f"{split.describe()}.")
        for note in split.notes:
            st.info(note)
        if not split.stratified and config.stratify and strategy == "random":
            st.warning("Stratification was requested but a class was too small "
                       "to appear in every split, so a plain random split was "
                       "used.")

    if st.session_state.model is None:
        return

    model = st.session_state.model
    results = st.session_state.results
    st.divider()
    st.subheader("Results")
    st.caption(
        f"Dataset **{model.dataset_name}** "
        f"({'SYNTHETIC' if model.is_synthetic else 'uploaded file'}, content "
        f"`{model.dataset_fingerprint or 'n/a'}`), {model.n_rows_used:,} rows, "
        f"split {model.split_sizes} by **{model.split_strategy}**"
        + (f" on `{model.split_column}`" if model.split_column else "")
        + f", seed {model.config.random_state}, settings fingerprint "
        f"`{model.fingerprint}`."
    )
    runs = st.session_state.runs_on_data
    if runs > 1:
        st.warning(
            f"You have trained {runs} times on this dataset in this session, "
            "and each run reported a test score. Choosing settings by "
            "comparing test scores turns the test split into a validation "
            "split; compare settings on validation or resampling results."
        )
    overlap = st.session_state.overlap
    for split_name, count in overlap.items():
        if count:
            st.warning(
                f"{count:,} {split_name} row(s) have a feature vector identical "
                "to a training row (labels may differ). Those rows were "
                "effectively seen in training, which inflates the score."
            )

    resampling = st.session_state.resampling
    if resampling is not None:
        st.markdown(f"**Repeated resampling** ({resampling.scheme} folds, "
                    f"{resampling.n_folds_run} folds over "
                    f"{resampling.n_rows:,} development rows; test split not "
                    "used)")
        st.dataframe(resampling.summary, hide_index=True, width="stretch")
        for note in resampling.notes:
            st.caption(note)

    split_names = [r.split_name for r in results]
    chosen_name = st.radio("Split to report", split_names,
                           index=len(split_names) - 1, horizontal=True)
    result = next(r for r in results if r.split_name == chosen_name)
    if chosen_name == "test":
        st.caption("The test split was not used while choosing settings. If "
                   "you retrain repeatedly and keep the best test score, it "
                   "stops being an honest estimate.")

    cols = st.columns(len(result.headline))
    for col, (metric, value) in zip(cols, result.headline.items()):
        col.metric(metric.replace("_", " "), f"{value:.3f}",
                   help=METRIC_GLOSSARY.get(metric, ""))
    for note in result.notes:
        st.info(note)

    left, right = st.columns(2)
    with left:
        st.altair_chart(
            charts.confusion_chart(result.confusion,
                                   f"Confusion matrix - {chosen_name} split"),
            width="stretch")
        if len(model.class_names) == 2:
            st.caption("Rows are the truth, columns the prediction. "
                       "Off-diagonal cells are the errors: missed attacks "
                       "(bottom-left) and false alarms (top-right).")
        else:
            st.caption("Rows are the truth, columns the prediction. Every "
                       "off-diagonal cell is a confusion between two classes.")
    with right:
        st.markdown("**Per-class metrics**")
        st.dataframe(result.per_class, hide_index=True, width="stretch")
        importances = model.feature_importances()
        if importances is not None:
            st.altair_chart(charts.importance_chart(importances),
                            width="stretch")
            st.caption("Importance measures how much the model relies on a "
                       "feature, not whether the feature causes attacks.")

    if result.roc_curve is not None:
        c1, c2 = st.columns(2)
        c1.altair_chart(charts.roc_chart(result.roc_curve,
                                         result.headline["roc_auc"]),
                        width="stretch")
        c2.altair_chart(charts.pr_chart(result.pr_curve,
                                        result.headline["pr_auc"],
                                        result.positive_rate),
                        width="stretch")

        split = st.session_state.split
        X = split.X_test if chosen_name == "test" else split.X_val
        y = split.y_test if chosen_name == "test" else split.y_val
        score = model.positive_scores(X)
        if score is not None:
            st.subheader("How the threshold trades false alarms for misses")
            if chosen_name == "test":
                st.warning("You are looking at the test split. Pick a "
                           "threshold on the validation split; reading it off "
                           "the test split makes the test score optimistic.")
            st.caption("Scores are the model's raw outputs. There is no "
                       "universally correct threshold: the right one depends "
                       "on what a missed attack and a false alarm each cost "
                       "where the model would be used.")
            table = threshold_table(y, score, positive_class=model.positive_class)
            st.altair_chart(charts.threshold_chart(table), width="stretch")
            pick = st.select_slider("Inspect a threshold",
                                    options=list(table["threshold"]), value=0.5)
            row = table.loc[table["threshold"] == pick].iloc[0]
            t1, t2, t3, t4 = st.columns(4)
            t1.metric("Flagged", f"{row['flagged']:,}")
            t2.metric("False alarms (FP)", f"{row['false_positives']:,}")
            t3.metric("Missed attacks (FN)", f"{row['false_negatives']:,}")
            t4.metric("Caught attacks (TP)", f"{row['true_positives']:,}")
            with st.expander("Threshold table"):
                st.dataframe(table, hide_index=True, width="stretch")

    calibration = st.session_state.calibration
    if calibration is not None:
        with st.expander(f"Do the raw scores behave like probabilities? "
                         f"(calibration check, {calibration.split_name} split)"):
            c1, c2 = st.columns(2)
            c1.metric("Brier score", f"{calibration.brier:.4f}",
                      help=METRIC_GLOSSARY["brier"])
            c2.metric("Base-rate reference", f"{calibration.brier_reference:.4f}")
            st.altair_chart(charts.reliability_chart(calibration.table),
                            width="stretch")
            for note in calibration.notes:
                st.caption(note)
    elif model.positive_class is not None and len(model.class_names) == 2:
        st.caption("Calibration check not shown: the evaluation split is too "
                   "small, has too few attacks, or the model gives no scores.")

    if st.session_state.baseline_results:
        st.subheader("Baseline comparison")
        rows = [result] + [
            r for r in st.session_state.baseline_results
            if r.split_name == chosen_name
        ]
        table = comparison_table(rows)
        st.dataframe(table, hide_index=True, width="stretch")
        st.altair_chart(charts.comparison_chart(table), width="stretch")
        st.caption("Compared on the same dataset and the same split. A model "
                   "that does not clearly beat both baselines has learned "
                   "nothing useful.")


def page_analyse() -> None:
    st.title("4. Analyse a flow")
    if not require_model():
        return
    model = st.session_state.model
    synthetic_notice()

    st.warning(
        "This scores **one hand-entered flow record** against the model you "
        "trained. It is not a live check of anything, and the output is a "
        "prediction, not a verdict."
    )
    st.caption(
        f"Inputs follow the {len(model.feature_names)} features of the trained "
        f"model ({model.dataset_name}). Defaults are training-split medians; "
        "each field's help shows the range seen in the training split. Values "
        "outside it are accepted but flagged after scoring."
    )
    if model.raw_label_mapping and model.positive_class is not None:
        st.caption("Class meaning: " + "; ".join(
            f"{model.class_names[c]} = "
            + ", ".join(k for k, v in model.raw_label_mapping.items() if v == c)[:120]
            for c in sorted(model.class_names)))

    clean = st.session_state.clean
    ranges = model.feature_ranges

    with st.form("flow_form"):
        values: dict[str, object] = {}
        columns = st.columns(3)
        for index, name in enumerate(model.feature_names):
            target = columns[index % 3]
            rng = ranges.get(name)
            if rng is not None and rng.kind == "categorical":
                options = list(rng.categories)[:200] or ["(none)"]
                values[name] = target.selectbox(
                    name, options, key=f"f_{name}",
                    help=f"{len(rng.categories)} categories seen in training.")
            elif rng is not None and rng.minimum is not None:
                values[name] = target.number_input(
                    name, value=float(rng.median), format="%.4f", key=f"f_{name}",
                    help=(f"Training split: min {rng.minimum:g}, 1st pct "
                          f"{rng.p01:g}, median {rng.median:g}, 99th pct "
                          f"{rng.p99:g}, max {rng.maximum:g}."),
                )
            else:
                values[name] = target.number_input(
                    name, value=None, format="%.4f", key=f"f_{name}",
                    help="No usable training values; it will be imputed.")
        analyse = st.form_submit_button("Score this flow", type="primary")

    if not analyse:
        return

    try:
        row = align_to_schema(values, model.feature_names, reference=clean)
        prediction = int(model.predict(row)[0])
        proba = model.predict_proba(row)
    except ValueError as exc:
        st.error(f"Input does not match the model's feature schema: {exc}")
        return
    except Exception as exc:  # pragma: no cover - surfaced to the UI
        safe_error("Could not score this flow", exc)
        return

    findings = check_row_against_ranges(values, ranges)
    verdict = familiarity_verdict(findings)

    name = model.class_names.get(prediction, str(prediction))
    confidence = None
    if proba is not None:
        classes = list(getattr(model.pipeline[-1], "classes_", []))
        if prediction in classes:
            confidence = float(proba[0, classes.index(prediction)])

    headline = f"Model prediction: **{name}**"
    if confidence is not None:
        headline += f" (raw model score {confidence:.2f}, not a probability)"
    if name == "benign":
        st.success(headline)
    else:
        st.error(headline)

    st.caption(
        "This is the output of a statistical model fitted to "
        f"**{model.dataset_name}**"
        + (" - SYNTHETIC DATA, so this prediction demonstrates the mechanics "
           "and nothing more." if model.is_synthetic else ".")
        + " The score is the estimator's raw output, which is not a "
        "calibrated likelihood that an intrusion occurred. Treat the result as "
        "one input to a human investigation, never as a finding."
    )

    if verdict == "outside":
        st.warning(
            "**Uncertain: outside familiar data.** At least one value lies "
            "outside the range seen in the training split, or is a category "
            "the model never saw. The model has no data there, so this "
            "prediction is an extrapolation and deserves less weight."
        )
    elif verdict == "unusual":
        st.info("Some values fall in the sparse tails (outside the 1st-99th "
                "percentile) of the training split; treat the prediction with "
                "extra caution.")
    if findings:
        with st.expander(f"Range check ({len(findings)} finding(s))",
                         expanded=verdict == "outside"):
            st.dataframe(pd.DataFrame([
                {"feature": f.feature, "value": str(f.value), "finding": f.level,
                 "detail": f.detail} for f in findings
            ]), hide_index=True, width="stretch")
    st.caption("The range check compares each value with the training split "
               "one feature at a time. It cannot see unusual *combinations* "
               "of in-range values, and a familiar-looking row can still be "
               "misclassified.")

    if proba is not None:
        scores = pd.DataFrame({
            "class": [model.class_names.get(int(c), str(c))
                      for c in model.pipeline[-1].classes_],
            "raw score": proba[0].round(4),
        })
        st.dataframe(scores, hide_index=True, width="content")

    with st.expander("Values sent to the model"):
        st.dataframe(row, hide_index=True, width="stretch")


def page_export() -> None:
    st.title("5. Export")
    if not require_model():
        return
    model = st.session_state.model
    results = st.session_state.results
    synthetic_notice()

    st.info(
        "Nothing is written to disk until you click a button below; the file "
        "is then produced in memory and downloaded by your browser. Every "
        "export carries its dataset name, whether that data is synthetic, and "
        "the caveat that predictions are not verdicts."
    )

    include_features = st.toggle(
        "Include feature values in the predictions file", value=False,
        help="Off by default so an exported results file does not copy flow "
             "records out of the session. Turn it on only if the destination "
             "is as trusted as the source data.",
    )
    if include_features:
        st.warning("The export will contain the feature values of every row "
                   "in the chosen split.")

    split = st.session_state.split
    choice = st.radio("Split to export predictions for",
                      ["test", "validation"], horizontal=True)
    if choice == "validation" and not len(split.X_val):
        st.caption("No validation split was created for this run.")
        X, y = split.X_test, split.y_test
        choice = "test"
    else:
        X = split.X_test if choice == "test" else split.X_val
        y = split.y_test if choice == "test" else split.y_val

    stamp = f"{model.fingerprint}_{choice}"
    if model.is_synthetic:
        stamp = "SYNTHETIC_" + stamp
    extras = dict(
        baseline_results=st.session_state.baseline_results,
        resampling=st.session_state.resampling,
        calibration=st.session_state.calibration,
    )
    diag = st.session_state.diagnostics
    report = st.session_state.report
    diagnostics = {
        "cross_split_identical_feature_rows": st.session_state.overlap,
        "identifier_columns_excluded": report.metadata_columns,
        "suspected_label_leaks": report.suspected_label_leaks,
        "exact_duplicates_removed_at_load": report.n_duplicates_removed,
    }
    if diag is not None and diag[0] == st.session_state.data_key:
        diagnostics["duplicates"] = diag[1].as_dict()
    c1, c2, c3, c4 = st.columns(4)
    c1.download_button(
        "Metrics (CSV)",
        export.metrics_csv(results + st.session_state.baseline_results),
        file_name=f"nids_metrics_{stamp}.csv", mime="text/csv",
        width="stretch",
    )
    c2.download_button(
        "Full run record (JSON)",
        export.results_json(model, results, diagnostics=diagnostics, **extras),
        file_name=f"nids_run_{stamp}.json", mime="application/json",
        width="stretch",
    )
    c3.download_button(
        "Summary report (Markdown)",
        export.report_markdown(model, results, **extras),
        file_name=f"nids_report_{stamp}.md", mime="text/markdown",
        width="stretch",
    )
    c4.download_button(
        "Predictions (CSV)",
        export.predictions_csv(model, X, y, include_features=include_features),
        file_name=f"nids_predictions_{stamp}.csv", mime="text/csv",
        width="stretch",
    )

    st.subheader("Preview of the run record")
    st.code(export.report_markdown(model, results, **extras).decode("utf-8"),
            language="markdown")


def page_about() -> None:
    st.title("About & limitations")

    st.warning("**This is not a security product.** " + NOT_A_MONITOR)

    st.subheader("What the three data modes mean")
    st.markdown(
        "| Mode | What it is | What a score means |\n"
        "| --- | --- | --- |\n"
        "| **Synthetic demo** | Rows generated from hand-written "
        "distributions in `nids/data.py`. | Shows the workflow runs. Says "
        "nothing about detecting real intrusions. |\n"
        "| **Uploaded dataset** | A labelled CSV you supply, scored offline. "
        "| An offline evaluation on *that file and that split* only. |\n"
        "| **Live traffic source** | **Not implemented.** | Nothing - there is "
        "no traffic integration in this project. |"
    )

    st.subheader("Known limitations")
    st.markdown(
        "- **No live capture.** There is no packet capture, no interface "
        "monitoring, no agent and no persistence. By design, and out of "
        "scope.\n"
        "- **Benchmarks are not transferable.** Public flow datasets have "
        "documented labelling and collection problems, and a model fitted to "
        "one network's traffic generally degrades on another's.\n"
        "- **No concept-drift handling.** Attack behaviour changes; a model "
        "fitted once is not re-validated here.\n"
        "- **Importances are not explanations.** They show what the model "
        "leaned on, not what causes an attack.\n"
        "- **Probabilities are uncalibrated.** A score of 0.9 is not a 90% "
        "chance of an intrusion. The calibration check on the Train page "
        "measures how far off scores are on one split; it does not fix "
        "them.\n"
        "- **Resampling intervals are optimistic.** Folds share rows, so the "
        "+/- interval understates uncertainty and describes only this "
        "dataset.\n"
        "- **The range check is per feature.** 'Outside familiar data' means a "
        "value beyond the training split's min-max or an unseen category. It "
        "misses unusual combinations of in-range values and is not drift "
        "detection.\n"
        "- **Group/time splits need real metadata.** They are offered only "
        "when the file has an IP, flow-ID or timestamp column; groups are "
        "never inferred.\n"
        "- **Repeated test-set use erodes the estimate.** Tune on the "
        "validation split; look at the test split once.\n"
        "- **Unvalidated.** Nothing here has been tested against operational "
        "traffic or reviewed as a security control."
    )

    st.subheader("Data handling")
    st.markdown(
        "- Uploads are parsed in memory and held for the session only. The "
        "app writes no file and makes no network request with your data.\n"
        "- No flow contents, payloads or row values are logged.\n"
        "- Exports are generated on click, and by default omit feature "
        "values.\n"
        "- Upload flow statistics, not packet payloads or personal data."
    )

    st.subheader("Metric glossary")
    st.dataframe(
        pd.DataFrame({"metric": list(METRIC_GLOSSARY),
                      "meaning": list(METRIC_GLOSSARY.values())}),
        hide_index=True, width="stretch",
    )

    st.subheader("Intended use")
    st.markdown(
        "Teaching and coursework: how a supervised classifier is trained and "
        "honestly evaluated on labelled network-flow data. Defensive and "
        "educational only."
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    init_state()
    with st.sidebar:
        st.markdown("### Network flow classifier")
        st.caption("Educational · offline · no packet capture")
        page = st.radio("Section", PAGES, label_visibility="collapsed")
        st.divider()
        loaded = st.session_state.loaded
        if loaded is None:
            st.caption("No dataset loaded.")
        else:
            st.caption(f"**Data:** {loaded.source_name}")
            if loaded.is_synthetic:
                st.caption(":red[Synthetic - demo only]")
        model = st.session_state.model
        st.caption(
            f"**Model:** {MODEL_CHOICES.get(model.config.model_key)}"
            if model else "**Model:** not trained"
        )
        if st.button("Reset session", width="stretch"):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()

    {
        "Overview": page_overview,
        "1. Data": page_data,
        "2. Explore": page_explore,
        "3. Train & evaluate": page_train,
        "4. Analyse a flow": page_analyse,
        "5. Export": page_export,
        "About & limitations": page_about,
    }[page]()


if __name__ == "__main__":
    main()
