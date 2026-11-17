"""Four checks for the frozen seven-feature H2 clustering preprocessing.

Run from the project root: python -m unittest discover -s tests -v
Requires the previously saved fitted preprocessing outputs.
"""

import unittest
import numpy as np
import pandas as pd

from common_preprocessing import prepare_common_data
from clustering_preprocessing import (
    DATA,
    OUT,
    clean_inputs,
    transform_with_saved_preprocessor,
)


class TestClusteringPreprocessing(unittest.TestCase):
    """Check validation, cleaning, and reproducibility without refitting."""

    @staticmethod
    def example_booking():
        return pd.DataFrame([{
            "LeadTime": 30,
            "StaysInWeekendNights": 1,
            "StaysInWeekNights": 2,
            "Adults": 2,
            "Children": np.nan,
            "MarketSegment": "Online TA   ",
            "ReservedRoomType": " A ",
        }])

    def test_01_invalid_numeric_text_is_rejected(self):
        booking = self.example_booking()
        booking["Adults"] = booking["Adults"].astype(object)
        booking.loc[0, "Adults"] = "two"
        with self.assertRaisesRegex(ValueError, "Invalid numerical text in Adults"):
            clean_inputs(booking)

    def test_02_negative_and_missing_required_numbers_are_rejected(self):
        for column, value in (
            ("LeadTime", -1),
            ("StaysInWeekNights", -2),
            ("LeadTime", np.nan),
        ):
            with self.subTest(column=column, value=value):
                booking = self.example_booking()
                booking.loc[0, column] = value
                with self.assertRaises(ValueError):
                    clean_inputs(booking)

    def test_03_categories_and_missing_children_are_handled(self):
        booking = self.example_booking()
        cleaned = clean_inputs(booking)
        self.assertEqual(cleaned.loc[0, "MarketSegment"], "Online TA")
        self.assertEqual(cleaned.loc[0, "ReservedRoomType"], "A")
        self.assertTrue(pd.isna(cleaned.loc[0, "Children"]))

        # In the H2 training fit, the median number of children is zero.
        equivalent = booking.copy()
        equivalent.loc[0, "Children"] = 0
        equivalent.loc[0, "MarketSegment"] = "Online TA"
        equivalent.loc[0, "ReservedRoomType"] = "A"
        actual = transform_with_saved_preprocessor(booking)
        expected = transform_with_saved_preprocessor(equivalent)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        self.assertEqual(actual.shape, (1, 20))
        self.assertTrue(np.isfinite(actual).all())

    def test_04_reloaded_pipeline_matches_saved_train_vectors(self):
        matrix_path = OUT / "core_7features_50_50.npz"
        self.assertTrue(matrix_path.is_file(), f"Missing {matrix_path}")
        self.assertTrue((OUT / "fitted_preprocessor.joblib").is_file())

        with np.load(matrix_path) as data:
            train_ids = data["train_row_ids"]
            positions = list(range(min(5, len(train_ids))))
            df, _ = prepare_common_data(DATA)
            missing = np.flatnonzero(df.loc[train_ids, "Children"].isna().to_numpy())
            if len(missing):
                positions.append(int(missing[0]))
            positions = sorted(set(positions))
            expected = data["X_train"][positions]
            bookings = df.loc[train_ids[positions]]

        actual = transform_with_saved_preprocessor(bookings)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        self.assertEqual(actual.shape[1], 20)


if __name__ == "__main__":
    unittest.main()
