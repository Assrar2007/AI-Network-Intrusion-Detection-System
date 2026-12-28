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

The app opens at <http://localhost:8501>. To run the tests:

```bash
pip install pytest
python -m pytest tests -q
```

### Dependencies

`streamlit`, `pandas`, `numpy`, `scikit-learn`, `tabulate`. Charts use Altair,
which ships with Streamlit. `matplotlib` and `seaborn` were dropped in this
version. Developed and verified against Streamlit 1.69, pandas 3.0,
NumPy 2.5, scikit-learn 1.9, Altair 6.4; `requirements.txt` sets lower bounds
rather than exact pins.

### Deployment

Any host that runs a Streamlit process works (Streamlit Community Cloud,
a container, a VM). The app is stateless between sessions: it writes no files,
keeps no database and makes no outbound requests with your data. If you deploy
it where others can reach it, remember that anyone who can open the page can
upload a file and consume the machine's CPU and memory — put it behind
authentication, and do not place real capture data on a shared host.

## Workflow

1. **Data** — generate the synthetic demo set, or upload a labelled flow CSV.
   The file is parsed, validated and cleaned; every problem found is reported
   in plain language.
2. **Explore** — class balance, per-feature summary statistics, distributions
   and box plots split by class, and a feature correlation matrix.
3. **Train & evaluate** — choose a model and its settings, split the data,
   fit, and read the results against two trivial baselines.
4. **Analyse a flow** — score one hand-entered flow record against the trained
   model's exact feature schema.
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
- columns with no usable values, constant columns, and categorical columns
  with more than 100 distinct values (dropped);
- severe class imbalance, with a pointer to recall and PR-AUC.

Labels map to benign/attack by default (`BENIGN`, `normal`, `0`, `false` → benign);
multi-class mode keeps every distinct label instead.

## Model and evaluation choices

**Models.** Random forest (default), logistic regression, decision tree,
histogram gradient boosting, plus two baselines: a majority-class predictor
and a frequency-matched random guess. A model that does not clearly beat both
baselines has learned nothing, so they are fitted and shown alongside it on
the same split.

**Reproducibility.** A `TrainingConfig` holds everything that determines a run
— model, hyper-parameters, split fractions, seed — and hashes to a short
*fingerprint* shown in the UI and written into every export. Changing the data
or any setting changes the fingerprint and marks the cached model stale rather
than silently serving old results.

**Leakage prevention.**

- The data is split **before** any preprocessing is fitted.
- Imputation, scaling and one-hot encoding live inside a scikit-learn
  `Pipeline`, fitted on the training split only and applied unchanged
  elsewhere.
- Splits are stratified when every class is large enough, and fall back to a
  plain random split with an explicit warning when they are not.
- The validation split is for comparing settings; the test split is scored
  once at the end. The UI says so, because repeatedly retraining and keeping
  the best test score destroys the estimate.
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

Also shown: per-class precision/recall/F1/support, a confusion matrix, ROC and
precision-recall curves, model feature importances, and a threshold sweep so
the precision/recall trade-off at operating points other than 0.5 is visible.

## Privacy and data handling

- Uploads are parsed **in memory** for the session only. The app writes no
  file, keeps no database and makes no outbound request with your data.
- **No flow contents, payload bytes or row values are logged.**
- Nothing is persisted unless you click a download button; exports are built
  in memory at that moment.
- Prediction exports **omit feature values by default**, so a results file need
  not copy flow records out of the session. Including them is an explicit
  opt-in with a warning.
- Every export carries the dataset name, whether the data is synthetic, the
  settings fingerprint and the caveat that predictions are not verdicts.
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
  intrusion.
- **Single-split estimates.** No cross-validation or repeated-run confidence
  intervals; a single held-out score carries real variance.
- **Unvalidated.** Nothing here has been tested against operational traffic or
  reviewed as a security control.

## Project layout

```
app.py                  Streamlit presentation layer only
nids/schema.py          Supported CSV layouts, column-name normalisation
nids/data.py            CSV parsing, synthetic demo generator
nids/validation.py      Schema checks, cleaning, structured issue reporting
nids/preprocessing.py   Pipelines fitted on training data only
nids/splitting.py       Leakage-safe stratified train/validation/test split
nids/training.py        Model registry, reproducible config, fitted model
nids/evaluation.py      Metrics, curves, baselines, threshold sweep
nids/export.py          In-memory export payloads
nids/charts.py          Altair chart builders
tests/                  pytest suite
```

## Tests

112 tests cover column normalisation and schema detection, validation and
cleaning (missing columns, bad labels, duplicates, `Infinity`, imbalance,
limits), leakage-safe splitting (disjoint parts, reproducibility,
stratification, fallback), preprocessing fitted on training data only, feature
order preservation at inference, metric correctness against hand-computed
cases, export provenance and caveats, and chart rendering.

```bash
python -m pytest tests -q
```

## Licence and intended use

Teaching and coursework: how a supervised classifier is trained and honestly
evaluated on labelled network-flow data. Defensive and educational only.
