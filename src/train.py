import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit

FEATURES = ["tce_period", "tce_duration", "tce_depth"]


def load_tce(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, comment="#")
    if "av_training_set" not in frame.columns:
        raise ValueError("TCE table must contain av_training_set")

    required = {"kepid", *FEATURES}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"TCE table is missing columns: {sorted(missing)}")

    frame = frame[frame["av_training_set"].isin(["PC", "AFP", "NTP"])].copy()
    frame["planet"] = (frame["av_training_set"] == "PC").astype(np.int64)
    frame = frame.replace([np.inf, -np.inf], np.nan)
    frame = frame.dropna(subset=["kepid", "planet", *FEATURES])
    if frame["planet"].nunique() < 2:
        raise ValueError("Both planet and false-positive labels are required")
    return frame


def star_split(frame: pd.DataFrame, seed: int) -> tuple[np.ndarray, np.ndarray]:
    unique_stars = frame["kepid"].nunique()
    if unique_stars < 20:
        raise ValueError("At least 20 distinct stars are required for a star-level split")
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    train_idx, test_idx = next(splitter.split(frame, groups=frame["kepid"]))
    return train_idx, test_idx


def train_model(frame: pd.DataFrame, seed: int = 42) -> dict:
    frame = frame.copy()
    if "planet" not in frame.columns:
        if "av_training_set" not in frame.columns:
            raise ValueError("Input must contain planet or av_training_set")
        frame["planet"] = (frame["av_training_set"] == "PC").astype(np.int64)
    missing = set(FEATURES).difference(frame.columns)
    if missing:
        raise ValueError(f"Input is missing feature columns: {sorted(missing)}")

    train_idx, test_idx = star_split(frame, seed)
    train = frame.iloc[train_idx]
    test = frame.iloc[test_idx]

    model = HistGradientBoostingClassifier(
        learning_rate=0.08,
        max_leaf_nodes=15,
        max_iter=150,
        l2_regularization=1.0,
        random_state=seed,
    )
    model.fit(train[FEATURES], train["planet"])

    scores = model.predict_proba(test[FEATURES])[:, 1]
    precision, recall, thresholds = precision_recall_curve(test["planet"], scores)
    operating_index = int(np.argmax((2 * precision * recall) / (precision + recall + 1e-12)))
    threshold = float(thresholds[min(operating_index, len(thresholds) - 1)])
    predictions = (scores >= threshold).astype(np.int64)

    tp = int(np.sum((predictions == 1) & (test["planet"].values == 1)))
    fp = int(np.sum((predictions == 1) & (test["planet"].values == 0)))
    fn = int(np.sum((predictions == 0) & (test["planet"].values == 1)))

    return {
        "model": model,
        "threshold": threshold,
        "auc": float(roc_auc_score(test["planet"], scores)),
        "average_precision": float(average_precision_score(test["planet"], scores)),
        "brier_score": float(brier_score_loss(test["planet"], scores)),
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_stars": int(train["kepid"].nunique()),
        "test_stars": int(test["kepid"].nunique()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Kepler exoplanet baseline")
    parser.add_argument("--input", type=Path, default=Path("data/q1_q17_dr24_tce.csv"))
    parser.add_argument("--model-output", type=Path, default=Path("outputs/exoplanet_model.joblib"))
    parser.add_argument("--metrics-output", type=Path, default=Path("outputs/metrics.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    frame = load_tce(args.input)
    result = train_model(frame, args.seed)
    model = result.pop("model")
    threshold = result.pop("threshold")

    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "threshold": threshold}, args.model_output)
    args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_output.write_text(
        json.dumps({"data": "NASA Kepler DR24 TCE", "split": "grouped by kepid", **result, "threshold": threshold}, indent=2),
        encoding="utf-8",
    )

    print(json.dumps({"model": str(args.model_output), **result, "threshold": threshold}, indent=2))


if __name__ == "__main__":
    main()
