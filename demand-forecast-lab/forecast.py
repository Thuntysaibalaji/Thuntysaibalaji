"""Reproducible, one-day-ahead booking-demand forecasting on synthetic data."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["weekday_sin", "weekday_cos", "annual_sin", "annual_cos",
            "promotion", "trend", "lag_1", "lag_7"]


def generate_bookings(days: int = 540, seed: int = 42) -> pd.DataFrame:
    """Simulate bookings; the promotion calendar is known before each day."""
    if days < 90:
        raise ValueError("At least 90 days are required.")
    rng = np.random.default_rng(seed)
    t = np.arange(days)
    dates = pd.date_range("2024-01-01", periods=days, freq="D")
    promo = (t % 19 == 0).astype(int)
    values = (95 + .08 * t + 20 * np.sin(2 * np.pi * (t + 1) / 7)
              + 12 * np.cos(2 * np.pi * t / 365.25) + 24 * promo
              + rng.normal(0, 7, days))
    return pd.DataFrame({"date": dates, "promotion": promo,
                         "bookings": np.maximum(0, np.rint(values)).astype(int)})


def make_features(data: pd.DataFrame) -> pd.DataFrame:
    """Use calendar fields and only observations strictly before the target."""
    result = data.sort_values("date").reset_index(drop=True).copy()
    weekday = result["date"].dt.dayofweek
    day = (result["date"] - result["date"].iloc[0]).dt.days
    result["weekday_sin"] = np.sin(2 * np.pi * weekday / 7)
    result["weekday_cos"] = np.cos(2 * np.pi * weekday / 7)
    result["annual_sin"] = np.sin(2 * np.pi * day / 365.25)
    result["annual_cos"] = np.cos(2 * np.pi * day / 365.25)
    result["trend"] = day
    result["lag_1"] = result["bookings"].shift(1)
    result["lag_7"] = result["bookings"].shift(7)
    return result.dropna(subset=["lag_1", "lag_7"]).reset_index(drop=True)


def chronological_split(frame: pd.DataFrame, test_days: int = 90):
    if not 1 <= test_days < len(frame) - 30:
        raise ValueError("Need at least 31 training rows and one test row.")
    return frame.iloc[:-test_days].copy(), frame.iloc[-test_days:].copy()


def evaluate(days: int = 540, test_days: int = 90, seed: int = 42):
    features = make_features(generate_bookings(days, seed))
    train, test = chronological_split(features, test_days)
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    model.fit(train[FEATURES], train["bookings"])
    predictions = test[["date", "bookings"]].copy()
    predictions["weekly_naive"] = test["lag_7"]
    predictions["ridge"] = np.maximum(0, model.predict(test[FEATURES]))
    metrics = {}
    for name in ["weekly_naive", "ridge"]:
        metrics[name] = {
            "mae": float(mean_absolute_error(predictions["bookings"], predictions[name])),
            "rmse": float(root_mean_squared_error(predictions["bookings"], predictions[name])),
        }
    return train, predictions, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=540)
    parser.add_argument("--test-days", type=int, default=90)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"))
    args = parser.parse_args()
    train, predictions, metrics = evaluate(args.days, args.test_days, args.seed)
    print(f"Train: {train.date.min():%Y-%m-%d} to {train.date.max():%Y-%m-%d} ({len(train)} rows)")
    print(f"Test:  {predictions.date.min():%Y-%m-%d} to {predictions.date.max():%Y-%m-%d} ({len(predictions)} rows)")
    for name, scores in metrics.items():
        print(f"{name:14s} MAE={scores['mae']:.2f}  RMSE={scores['rmse']:.2f}")
    predictions.to_csv(args.output, index=False)
    print(f"Predictions saved to {args.output}")


if __name__ == "__main__":
    main()
