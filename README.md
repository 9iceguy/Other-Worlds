# Kepler Lab - Exoplanet Finder

An exoplanet classification project built from the NASA Kepler DR24 threshold-crossing-event table. It combines a star-level machine-learning baseline with a responsive browser interface for exploring candidate signals.

## What I built

- Downloads NASA Kepler DR24 TCE records from the Exoplanet Archive.
- Filters to planet candidates (PC), astrophysical false positives (AFP), and non-transiting phenomena (NTP).
- Splits by `kepid` into train, validation, and test sets, so signals from one star cannot leak across sets.
- Trains a HistGradientBoosting baseline using orbital period, transit duration, and transit depth.
- Selects the classification threshold on validation stars, then reports ROC-AUC, average precision, Brier score, precision, and recall on untouched test stars.
- Compares against an all-negative baseline to expose why accuracy alone is misleading.
- Provides a responsive interface for local/global light-curve examples and model context.

## Latest test-set results

These were produced by `python src/train.py` using seed 42. The threshold was selected on a separate validation-star set; the test set was not used for threshold selection.

| Metric | Model | All-negative baseline |
|---|---:|---:|
| ROC-AUC | 0.939 | Not meaningful for a constant prediction |
| Average precision | 0.789 | Not reported |
| Precision | 71.8% | 0% |
| Recall | 83.4% | 0% |
| Accuracy | Not used as a headline metric | 77.0% |

Split sizes: 5,919 train stars / 1,973 validation stars / 1,973 test stars. The input contains 15,737 labeled TCE signals. Results depend on the split seed and sklearn version; regenerate metrics with the documented command rather than treating these as universal model performance.

## Honest limitation

The browser chart is a demonstration interface with synthetic candidate curves. It is not trained on downloaded light curves and should not be described as an actual transit CNN. The ML baseline in this repository is reproducible and transparent; the next phase is downloading MAST light curves and training the two-view 1D CNN described in the original project brief.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run the machine-learning pipeline

```bash
python src/download_kepler.py
python src/train.py
pytest -q
```

The trained model is saved to `outputs/exoplanet_model.joblib`. Metrics are written to `outputs/metrics.json`.

## Run the interface

```bash
python -m http.server 4173
```

Open `http://localhost:4173`.

## Resume line

> Built a star-grouped Kepler DR24 exoplanet classifier using period, duration, and depth features; achieved 0.939 ROC-AUC, 71.8% precision, and 83.4% recall on 1,973 unseen stars, with threshold selection isolated to validation data.

Do not include the browser demo's hard-coded probabilities in your resume.
