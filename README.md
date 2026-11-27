# Kepler Lab - Exoplanet Finder

An exoplanet classification project built from the NASA Kepler DR24 threshold-crossing-event table. It combines a star-level machine-learning baseline with a responsive browser interface for exploring candidate signals.

## What I built

- Downloads NASA Kepler DR24 TCE records from the Exoplanet Archive.
- Filters to planet candidates (PC), astrophysical false positives (AFP), and non-transiting phenomena (NTP).
- Splits by `kepid`, so one star cannot appear in both training and test data.
- Trains a HistGradientBoosting baseline using orbital period, transit duration, and transit depth.
- Reports ROC-AUC, average precision, Brier score, precision, and recall on unseen stars.
- Provides a responsive interface for local/global light-curve examples and model context.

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

After producing a real evaluation, replace the placeholders:

> Built a star-grouped Kepler DR24 exoplanet classifier using period, duration, and depth features, reaching X ROC-AUC and Y precision on stars never seen during training versus a majority/all-negative baseline.

Do not include the browser demo's hard-coded probabilities in your resume.
