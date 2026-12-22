"""Regression tests for the data pipeline and time-based evaluation."""
import unittest

import numpy as np
import pandas as pd

from forecast import chronological_split, evaluate, generate_bookings, make_features


class ForecastTests(unittest.TestCase):
    def test_deterministic_generator(self):
        pd.testing.assert_frame_equal(generate_bookings(seed=7), generate_bookings(seed=7))

    def test_features_do_not_use_future_bookings(self):
        original = generate_bookings()
        modified = original.copy()
        modified.loc[100:, "bookings"] += 1000
        first = make_features(original)
        second = make_features(modified)
        cutoff = original.loc[100, "date"]
        columns = ["lag_1", "lag_7"]
        pd.testing.assert_frame_equal(
            first.loc[first.date <= cutoff, columns],
            second.loc[second.date <= cutoff, columns],
        )

    def test_lags_and_chronological_split(self):
        raw = generate_bookings()
        features = make_features(raw)
        self.assertEqual(features.loc[0, "lag_7"], raw.loc[0, "bookings"])
        self.assertEqual(features.loc[0, "lag_1"], raw.loc[6, "bookings"])
        train, test = chronological_split(features, 90)
        self.assertLess(train.date.max(), test.date.min())
        self.assertEqual(len(test), 90)

    def test_forecast_is_finite_and_nonnegative(self):
        _, predictions, metrics = evaluate()
        self.assertEqual(len(predictions), 90)
        self.assertTrue(np.isfinite(predictions["ridge"]).all())
        self.assertTrue((predictions["ridge"] >= 0).all())
        for scores in metrics.values():
            self.assertGreaterEqual(scores["mae"], 0)
            self.assertGreaterEqual(scores["rmse"], scores["mae"] - 1e-10)

    def test_invalid_split(self):
        with self.assertRaises(ValueError):
            chronological_split(make_features(generate_bookings()), 530)


if __name__ == "__main__":
    unittest.main()
