import numpy as np
import pandas as pd

from src.train import load_tce, star_split, train_model


def make_tce(rows_per_star: int = 2) -> pd.DataFrame:
    records = []
    rng = np.random.default_rng(42)
    for star in range(30):
        planet = star % 2 == 0
        for row in range(rows_per_star):
            records.append({
                "kepid": 1000 + star,
                "tce_period": rng.uniform(2, 20),
                "tce_duration": rng.uniform(2, 8),
                "tce_depth": rng.uniform(0.02, 0.2) if planet else rng.uniform(0.5, 2),
                "av_training_set": "PC" if planet else "AFP",
            })
    return pd.DataFrame(records)


def test_load_tce_filters_and_labels(tmp_path) -> None:
    frame = make_tce()
    frame.loc[0, "av_training_set"] = "UNK"
    path = tmp_path / "tce.csv"
    frame.to_csv(path, index=False)

    loaded = load_tce(path)

    assert "UNK" not in loaded["av_training_set"].values
    assert set(loaded["planet"].unique()) == {0, 1}


def test_star_split_keeps_stars_separate() -> None:
    frame = make_tce()
    train_idx, validation_idx, test_idx = star_split(frame, seed=42)

    train_stars = set(frame.iloc[train_idx]["kepid"])
    validation_stars = set(frame.iloc[validation_idx]["kepid"])
    test_stars = set(frame.iloc[test_idx]["kepid"])
    assert train_stars.isdisjoint(validation_stars)
    assert train_stars.isdisjoint(test_stars)
    assert validation_stars.isdisjoint(test_stars)


def test_training_returns_holdout_metrics() -> None:
    frame = make_tce(rows_per_star=4)

    result = train_model(frame, seed=42)

    assert 0 <= result["auc"] <= 1
    assert 0 <= result["precision"] <= 1
    assert 0 <= result["recall"] <= 1
    assert result["test_stars"] > 0
    assert result["validation_stars"] > 0
    assert 0 <= result["baseline_all_negative_accuracy"] <= 1
    assert result["baseline_all_negative_precision"] == 0
    assert result["baseline_all_negative_recall"] == 0
