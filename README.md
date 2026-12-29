# Network flow classifier (educational NIDS workbench)

An offline Streamlit workbench for training and honestly evaluating supervised
classifiers on **labelled network-flow CSV data**.

> ## Read this first
>
> **This is not a network monitor and not a security product.** It captures no
> packets, watches no interface, runs no agent and sees no live traffic. It
> reads rows from a CSV file you give it.
>
> **Synthetic demo results prove nothing about real-world intrusion
> detection.** The built-in demo dataset is generated from hand-written
> probability distributions in `nids/data.py`. It exists so the workflow can be
> explored without data. A 97% F1 on it is a statement about invented numbers.
>
> Model output is a **statistical prediction, not a verdict**. It is wrong in
> both directions, its probabilities are uncalibrated, and nothing here has
> been validated against operational traffic or reviewed as a security control.
>
> Scope: **defensive and educational only.**

## The three data modes, kept separate

| Mode | What it is | What a score means |
| --- | --- | --- |
| **Synthetic demo** | Rows generated from distributions written by hand. Labelled `BENIGN` / `SYNTHETIC-ATTACK`, and flagged as synthetic in the UI and in every export. | That the workflow runs. Nothing more. |
| **Uploaded dataset** | A labelled CSV you supply, evaluated offline. | An offline evaluation on *that file and that split*. Not a deployment result. |
| **Live traffic source** | **Not implemented.** | Nothing — there is no traffic integration in this project. |

## Setup

Requires Python 3.11 or newer.

```bash
git clone https://github.com/Assrar2007/AI-Network-Intrusion-Detection-System.git
cd AI-Network-Intrusion-Detection-System
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

The app opens at <http://localhost:8501>.

> **If `streamlit` is not found**, pip installed its launcher somewhere that
> is not on your `PATH`. Invoke it through the interpreter instead, which
> always works:
>
> ```bash
> python -m streamlit run app.py
> ```

To run the tests:

```bash
pip install pytest
python -m pytest tests -q
```

### Dependencies

`streamlit`, `pandas`, `numpy`, `scikit-learn`, `tabulate`. Charts use Altair,
which ships with Streamlit. `matplotlib` and `seaborn` were dropped in this
version.

`requirements.txt` pins exact versions — Streamlit 1.69.0, pandas 3.0.5,
NumPy 2.5.2, scikit-learn 1.9.0, tabulate 0.10.0 — rather than lower bounds,
so a deployment cannot drift onto an untested release. Those are the versions
the test suite runs against, and a test fails if the pins stop matching what
is installed.

## Deployment

The app is stateless between sessions: it writes no files, keeps no database
and makes no outbound requests with your data. Any host that runs a Streamlit
process works — Community Cloud, a container, a VM.

### Streamlit Community Cloud

1. Push the branch you want to deploy to GitHub.
2. At <https://share.streamlit.io>, choose **Create app** → deploy from a
   repository, and set:
   - **Repository:** `Assrar2007/AI-Network-Intrusion-Detection-System`
   - **Branch:** `main`
   - **Main file path:** `app.py`
3. Open **Advanced settings** and set the **Python version**. Community Cloud
   defaults to **3.12**, which is what the pins in `requirements.txt` were
   verified against. Leave it at 3.12 unless you have a reason not to.
4. Deploy. Later pushes to the selected branch redeploy automatically.

There is **no `runtime.txt`** in this repository, and adding one would not
help: Community Cloud selects the interpreter from that dropdown, not from a
file. The Streamlit docs also advise developing on the same Python version you
deploy on — worth knowing if you work locally on a newer interpreter than the
one the app runs on.

`requirements.txt` is the **only** dependency file here on purpose. Community
Cloud looks for `uv.lock`, `Pipfile`, `environment.yml`, `requirements.txt`
and `pyproject.toml` in that order, and more than one makes the resolved
environment ambiguous. Every version in it is pinned exactly and was checked
to install from binary wheels on CPython 3.12.

### `.streamlit/config.toml`

Applies both locally and when hosted:

| Setting | Value | Why |
| --- | --- | --- |
| `server.headless` | `true` | Required for a hosted process; stops it trying to open a browser. |
| `server.maxUploadSize` | `200` | Kept in step with `MAX_FILE_BYTES`, so the uploader and the validator quote the same limit. |
| `server.enableXsrfProtection`, `server.enableCORS` | `true` | Defaults, set explicitly so a future default change cannot quietly loosen them. |
| `browser.gatherUsageStats` | `false` | No usage statistics from the deployed app. |
| `client.showErrorDetails` | `"none"` | Viewers of a public app should not see tracebacks; they leak paths and versions. Handled errors still show their own message. |
| `theme.base`, `theme.primaryColor` | light, `#2c7fb8` | Matches the chart palette. |

While developing you usually want tracebacks back. Override without editing
the file:

```powershell
$env:STREAMLIT_CLIENT_SHOW_ERROR_DETAILS = "full"
```

### Before you make a deployment public

- Anyone who can open the page can upload a file and consume the host's CPU
  and memory. There is no authentication, no rate limiting and no quota.
- Put it behind access control if that matters, and **do not** put real
  capture data on a shared host.
- Hosting changes nothing about what the app stores: uploads stay in memory
  for the session and are never written to disk or persisted between runs.

## Workflow

1. **Data** — generate the synthetic demo set, or upload a labelled flow CSV.
   The file is parsed, validated and cleaned; every problem found is reported
   in plain language.
2. **Explore** — the raw-label-to-class mapping, read-only duplicate
   diagnostics, class balance, per-feature summary statistics, distributions
   and box plots split by class, and a feature correlation matrix.
3. **Train & evaluate** — choose a model, a split strategy (random, by group
   or by time) and its settings. Then fit and read the results: the trivial
   baselines on the same split, repeated resampling of the development rows,
   a threshold sweep with false-positive and false-negative counts, and a
   calibration check of the raw scores.
4. **Analyse a flow** — score one hand-entered flow record against the trained
   model's exact feature schema. Inputs show the training-split range of each
   feature, and values outside it are flagged.
5. **Export** — download metrics, a full run record, a Markdown summary and
   per-row predictions.

## Supported dataset schemas

Column names are matched case-, space- and punctuation-insensitively, so
`" Destination Port"`, `Destination_Port` and `destination port` are the same
column. Only a small *core* of columns is required per schema; any further
numeric column is used as an extra feature. Published flow-dataset column
lists are long and vary between releases and mirrors, so the app deliberately
requires only what it can check rather than claiming conformance to an
official specification.

| Schema | Required columns | Notes |
| --- | --- | --- |
| **CIC-style flow export** (CICIDS2017 / CSE-CIC-IDS2018 / CICFlowMeter) | `destination_port`, `flow_duration`, `total_fwd_packets`, `total_backward_packets`, `label` | [Reference](https://www.unb.ca/cic/datasets/ids-2017.html) |
| **NSL-KDD** | `duration`, `protocol_type`, `service`, `flag`, `src_bytes`, `dst_bytes`, `count`, `srv_count`, `label` | Headerless files can be given the documented 43-column header on upload. [Reference](https://www.unb.ca/cic/datasets/nsl.html) |
| **Generic** | A label column you name, plus at least two usable feature columns | For your own exports. |

### Validation and cleaning

On load the app checks structure and limits (200 MB, 500,000 rows, 500
columns, at least 50 rows, at least 2 features, at least 10 rows per class),
and reports:

- missing required columns, a missing or misnamed label column, column names
  that collide once normalised;
- rows with no label (dropped and counted);
- `Infinity`, `NaN` and non-numeric text in numeric columns (turned into
  missing values, then imputed later from the training split only);
- **exact duplicate rows** (removed by default — duplicates that straddle a
  split leak between train and test and inflate every score);
- **identifier columns** — `flow_id`, `source_ip`/`src_ip`,
  `destination_ip`/`dst_ip`, `source_port`/`src_port`, `timestamp` and index
  columns. These are kept out of the features by default, so a model cannot
  memorise hosts or capture times. They stay available as metadata for group-
  or time-aware splits. `destination_port` is a documented CIC feature and
  stays a feature. NSL-KDD's `difficulty` column is a per-record annotation
  derived from reference classifiers, so it is excluded too;
- **possible label leaks** — any low-cardinality feature that on its own
  determines the label exactly gets a warning;
- column names that are empty after normalisation, and collisions. The error
  names the original columns that collided;
- columns with no usable values, constant columns, and categorical columns
  with more than 100 distinct values (dropped);
- severe class imbalance, with a pointer to recall and PR-AUC.

**Label mapping is explicit.** In benign/attack mode you choose which raw label
values count as benign. The defaults are the schema's documented benign labels
(`BENIGN`, `normal`, `0`, `false`). Every other value becomes `attack`, which
is the **positive class** for precision, recall, PR-AUC and threshold analysis.
The full raw-value-to-class mapping is shown on the Explore page and written
into every export. Multi-class mode keeps every distinct label instead. Its
metrics are macro-averaged, it has no positive class, and it does not show ROC,
PR or threshold views.

**Duplicate diagnostics** on the Explore page are read-only. They count:

- feature-identical rows with different labels;
- near-duplicates, meaning rows that become identical when numeric features
  are rounded to 3 significant digits. This is a hint, and the count depends
  on the rounding.

After training, the app also counts validation and test rows whose feature
vector also appears in the training split.

## Model and evaluation choices

**Models.** Random forest (default), logistic regression, decision tree,
histogram gradient boosting, plus two baselines: a majority-class predictor
and a frequency-matched random guess. A model that does not clearly beat both
baselines has learned nothing, so they are fitted and shown alongside it on
the same split.

**Reproducibility.** A `TrainingConfig` holds everything that determines a run
— model, hyper-parameters, split fractions, split strategy and column, seed,
and a content hash of the cleaned dataset. It hashes to a short *fingerprint*
shown in the UI and written into every export. Changing the data
or any setting changes the fingerprint and marks the cached model stale rather
than silently serving old results.

**Leakage prevention.**

- The data is split **before** any preprocessing is fitted.
- Imputation, scaling and one-hot encoding live inside a scikit-learn
  `Pipeline`, fitted on the training split only and applied unchanged
  elsewhere.
- **Three split strategies.** *Random* is stratified when every class is
  large enough; otherwise it falls back to a plain random split with a
  warning. *By group* keeps every row with the same value of an identifier
  column (for example a source IP) in a single split. *By time* orders rows by
  `timestamp` and holds out the latest rows. Group and time splits are offered
  only when the file actually has such a column; groups are never inferred.
  Group split sizes follow group sizes, so they only approximate the
  requested shares. The app notes when a class is missing from a split.
- The validation split is for comparing settings; the test split is scored
  once at the end. The UI counts how many times you have trained on the
  current dataset and warns from the second run, because keeping the best
  test score destroys the estimate. Threshold inspection on the test split
  carries the same warning.
- Feature names and order are stored on the trained model; prediction
  reindexes to that order and raises if a trained feature is absent, so
  columns cannot silently shift between training and inference.

**Metrics.** Accuracy alone is meaningless on imbalanced data, so each run
reports:

| Metric | Meaning |
| --- | --- |
| Accuracy | Share of rows classified correctly. Misleading when one class dominates. |
| Balanced accuracy | Mean recall across classes; unaffected by imbalance. |
| Precision | Of the flows flagged as attack, the share that really were. Low precision means false alarms. |
| Recall | Of the real attacks, the share flagged. Low recall means missed attacks. |
| F1 | Harmonic mean of precision and recall. |
| MCC | A single balanced score from −1 to 1, where 0 is chance. |
| ROC-AUC | Probability an attack scores above a benign flow. Stays optimistic under heavy imbalance. |
| PR-AUC | Area under the precision-recall curve. The honest summary when attacks are rare — compare it to the attack base rate, not to 0.5. |

Also shown: per-class precision/recall/F1/support, a confusion matrix (which
grows with the number of classes), ROC and precision-recall curves, and model
feature importances. Where a metric is undefined, a note says so; for
example, the model never predicted a class (precision 0/0), or a class is
absent from the split (recall and AUC undefined).

**Repeated resampling (variance, not a single number).** This step is
optional and on by default. It refits the model *and both baselines on the
same folds* using only the development rows (train + validation); **the test
split is never used**. The fold scheme follows the split strategy:

- random: repeated stratified 5-fold;
- group: stratified group k-fold;
- time: forward-chaining folds, as a single pass.

It reports the mean, standard deviation, min/max and mean ± 1.96 standard
errors per metric. Folds share training rows, so that interval is optimistic.
It shows how much a score moves, and it is not a formal confidence interval.
Above 20,000 development rows the data is stratified-subsampled first, and
the app says so. Compute cost is roughly *(folds × repeats) × (model + 2
baselines)* fits.

**Thresholds.** For binary problems with scores, a sweep from 0.05 to 0.95
shows precision, recall and F1, plus true/false positive and negative counts
at each threshold. No threshold is universally correct: the right one depends
on what a missed attack and a false alarm each cost in practice. Choose it on
the validation split.

**Calibration check.** This *evaluates* the raw positive-class scores and
does not calibrate them. It reports a Brier score against an
"always predict the base rate" reference, and a quantile-binned reliability
curve on the validation split (or the test split when there is no validation
split). It is shown only with at least 100 rows and 20 positives. All scores
in the UI and in exports are labelled raw and uncalibrated.

**Models deliberately not added.** Neural networks or more model families
were not added. The four existing models plus baselines cover the teaching
use case, and more complexity would not make the evaluation more honest.

## Privacy and data handling

- Uploads are parsed **in memory** for the session only. The app writes no
  file, keeps no database and makes no outbound request with your data.
- **No flow contents, payload bytes or row values are logged.**
- Nothing is persisted unless you click a download button; exports are built
  in memory at that moment.
- Prediction exports **omit feature values by default**, so a results file need
  not copy flow records out of the session. Including them is an explicit
  opt-in with a warning.
- Every export carries a provenance block with these fields: dataset name and
  content fingerprint, synthetic flag, rows used, split sizes, strategy and
  column, seed, settings fingerprint, class names, positive class, raw label
  mapping, software versions, and `live_traffic: not implemented`. Metrics
  CSVs carry a `dataset_is_synthetic` column. Synthetic Markdown reports open
  with the synthetic warning, and synthetic export file names start with
  `SYNTHETIC_`.
- The JSON and Markdown exports include the baseline results, the resampling
  summary and the calibration check. The JSON also includes the duplicate and
  leakage diagnostics as counts, never row values.
- Upload flow *statistics*. Do not upload packet payloads, credentials or
  personal data.

## Limitations

- **No live capture, by design and out of scope.** No packet interception, no
  stealth monitoring, no persistence, no effect on any live system.
- **Benchmarks do not transfer.** Public flow datasets have documented
  labelling and collection problems, and a model fitted to one network's
  traffic generally degrades on another's.
- **No concept-drift handling.** Attack behaviour changes; nothing here
  re-validates a fitted model over time.
- **Importances are not explanations.** They show what the model leaned on,
  not what causes an attack.
- **Probabilities are uncalibrated.** A score of 0.9 is not a 90% chance of an
  intrusion. The calibration check measures how far off the scores are on one
  split; it does not fix them.
- **Resampling intervals are optimistic.** Folds overlap, so the ± interval
  understates uncertainty, and it describes only this dataset.
- **The range check is per feature.** "Outside familiar data" means a value
  outside the training split's min–max, or a category never seen in training.
  It cannot detect unusual *combinations* of in-range values. It is not drift
  detection, because nothing is monitored over time.
- **No cross-dataset evaluation.** Training on one dataset and testing on
  another is not offered, because the CIC and NSL-KDD schemas do not share a
  defensible feature or label mapping.
- **Unvalidated.** Nothing here has been tested against operational traffic or
  reviewed as a security control.

## Project layout

```
app.py                  Streamlit presentation layer only
nids/schema.py          Supported CSV layouts, column-name normalisation
nids/data.py            CSV parsing, synthetic demo generator
nids/validation.py      Schema checks, cleaning, structured issue reporting
nids/preprocessing.py   Pipelines fitted on training data only
nids/splitting.py       Leakage-safe random / group / time train/validation/test split
nids/resampling.py      Repeated k-fold on development rows (model + baselines)
nids/diagnostics.py     Read-only duplicate, overlap and feature-range checks
nids/training.py        Model registry, reproducible config, fitted model
nids/evaluation.py      Metrics, curves, baselines, threshold sweep
nids/export.py          In-memory export payloads
nids/charts.py          Altair chart builders
.streamlit/config.toml  Streamlit settings, local and hosted
tests/                  pytest suite
```

## Tests

The test suite covers column normalisation and schema detection, validation and
cleaning (missing columns, bad labels, duplicates, `Infinity`, imbalance,
limits), leakage-safe splitting (disjoint parts, reproducibility,
stratification, fallback), preprocessing fitted on training data only, feature
order preservation at inference, metric correctness against hand-computed
cases, undefined-metric notes, threshold error counts, calibration checks,
group/time splits, resampling that never touches test rows, identifier
exclusion and explicit label mapping, range checks, multi-class exports,
export provenance and caveats, chart rendering, a headless end-to-end run of
the Streamlit app (`tests/test_app_journey.py`), and the deployment config
(that `maxUploadSize` matches the app's own limit, that pins match what is
installed, and that only one dependency file is present).

```bash
python -m pytest tests -q
```

## Licence and intended use

Teaching and coursework: how a supervised classifier is trained and honestly
evaluated on labelled network-flow data. Defensive and educational only.
