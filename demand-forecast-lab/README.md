# Demand Forecast Lab

Can a simple supervised model beat a weekly baseline when predicting tomorrow's travel-booking volume?

This Python ML experiment generates a reproducible synthetic booking series, engineers calendar and lag features, compares Ridge regression against a weekly-naïve baseline, and presents the holdout results in an interactive dashboard.

## Reproduce the experiment

Python 3.12 is recommended. From this directory:

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python forecast.py
python -m streamlit run app.py
python -m unittest -v
```

The CLI writes `predictions.csv` with dates, observed booking counts and both predictions. The dashboard lets you change the holdout length and random seed, compare metrics, visualize the time series and download predictions.

## Evaluation

Default experiment: 540 daily observations, seed 42. Feature construction drops the first 7 observations. Training on 443 earlier rows (2024-01-08 to 2025-03-25) and evaluating on the final 90 days (2025-03-26 to 2025-06-23) gives:

| Method | MAE (bookings/day) | RMSE (bookings/day) |
|---|---:|---:|
| Weekly naïve (same day last week) | 10.04 | 12.97 |
| Ridge regression | 6.07 | 7.81 |

The Ridge model reduces MAE by approximately 39.6% in this synthetic experiment. The data have intentionally simulated weekly and yearly seasonality, a trend, scheduled promotions, and noise; these results **do not establish accuracy on real travel data**.

## Design

1. Generate deterministic daily booking counts and a known-in-advance promotion calendar.
2. Use weekday/yearly sine and cosine terms, a trend, and booking counts from one and seven days before the target.
3. Split by date (not random shuffling), fit a scaler and Ridge regression only on earlier data, and compare on unseen later dates.
4. Evaluate rolling one-day-ahead predictions with MAE and RMSE. Prior-day actual counts are assumed available. This is not a multi-day-ahead recursive forecast.

```text
Synthetic data → Calendar & lag features → Chronological split
                                            ├─ Weekly naïve baseline
                                            └─ Scaled Ridge regression
                                                     ↓
                                        Holdout MAE / RMSE / chart / CSV
```

## Files

- `forecast.py`: generation, features, chronological split, model evaluation, CLI.
- `app.py`: Streamlit dashboard.
- `test_forecast.py`: five automated tests covering determinism, lag leakage, split ordering, output validity and invalid split handling.
- `requirements.txt`: pinned runtime dependencies.

## Next steps

Replace simulation with authorized historical booking data, add walk-forward validation across several seasons, and compare against additional forecasting methods. Review and understand the code before presenting the project in an interview; this was built as an AI-assisted learning prototype.
