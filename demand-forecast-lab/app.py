"""Interactive dashboard: compare time-series forecasting approaches."""
import pandas as pd
import streamlit as st

from forecast import evaluate

st.set_page_config(page_title="Demand Forecast Lab", layout="wide")
st.title("Demand Forecast Lab")
st.caption("A reproducible experiment using simulated booking counts; not real market demand.")

with st.sidebar:
    st.header("Experiment settings")
    test_days = st.slider("Holdout days", 30, 150, 90, step=15)
    seed = st.number_input("Random seed", 0, 10000, 42)

train, predictions, metrics = evaluate(test_days=test_days, seed=int(seed))
baseline = metrics["weekly_naive"]["mae"]
ridge = metrics["ridge"]["mae"]
improvement = 100 * (baseline - ridge) / baseline if baseline else 0
a, b, c = st.columns(3)
a.metric("Weekly naïve MAE", f"{baseline:.2f}")
b.metric("Ridge MAE", f"{ridge:.2f}")
c.metric("MAE reduction", f"{improvement:.1f}%")
st.subheader("Holdout: actual vs predicted")
st.line_chart(predictions.set_index("date")[["bookings", "weekly_naive", "ridge"]])
st.caption("Rolling one-day-ahead evaluation: both methods may use the actual counts from prior days. "
           "The model is fit only on the training period.")
st.dataframe(pd.DataFrame(metrics).T.round(2), width="stretch")
st.download_button("Export predictions (CSV)", predictions.to_csv(index=False),
                   "predictions.csv", "text/csv")
st.info(f"Training rows: {len(train)} · Holdout rows: {len(predictions)}. "
        "Synthetic results illustrate evaluation, not real-world accuracy.")
