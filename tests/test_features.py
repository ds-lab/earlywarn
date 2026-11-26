import unittest
import polars as pl
from earlywarn.features.features import (
    rolling_features,
    rolling_area_under_the_curve,
    calculate_recovery_times,
)
from earlywarn.params import EXAMPLES


class TestFeatures(unittest.TestCase):
    """Comprehensive test suite for feature extraction functions with expected result validation."""

    def setUp(self):
        """Set up test data with known expected results."""
        # Simple test data for predictable calculations
        self.simple_df = pl.DataFrame(
            {
                "id": [1, 1, 1, 1, 2, 2, 2],
                "clock": [0, 1, 2, 3, 0, 1, 2],
                "value": [10.0, 20.0, 30.0, 40.0, 5.0, 15.0, 25.0],
                "binary": [0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0],
            }
        )

        # Sequential data for AUC testing
        self.auc_test_df = pl.DataFrame(
            {
                "id": [1, 1, 1, 1],
                "clock": [0, 10, 20, 30],  # 10-unit intervals
                "value": [
                    10.0,
                    20.0,
                    10.0,
                    30.0,
                ],  # Forms trapezoids 0.0, 150.0, 150.0, 200.0]
            }
        )

        # Recovery test data with known patterns
        self.recovery_test_df = pl.DataFrame(
            {
                "id": [1, 1, 1, 1, 1, 1, 1],
                "clock": [0, 1, 2, 3, 4, 5, 6],
                "value": [0.3, 0.8, 0.9, 0.2, 0.7, 0.1, 0.9],  # threshold = 0.5
                # Pattern: normal -> above -> above -> normal -> above -> normal -> above
                # Recovery periods: 2 units (from t=1 to t=3), 1 unit (from t=4 to t=5)
            }
        )

    def test_rolling_features_basic_calculations(self):
        """Test basic rolling feature calculations with known expected values."""
        result = rolling_features(
            self.simple_df,
            id_col="id",
            clock_col="clock",
            cols=["value"],
            rolling_window_size=None,  # Use all previous data
            risk_threshold=15.0,
        )

        # Test rolling mean calculations
        expected_means_patient_1 = [10.0, 15.0, 20.0, 25.0]  # Cumulative means
        expected_means_patient_2 = [5.0, 10.0, 15.0]

        patient_1_data = result.filter(pl.col("id") == 1).sort("clock")
        patient_2_data = result.filter(pl.col("id") == 2).sort("clock")

        actual_means_p1 = patient_1_data["rolling_mean_value"].to_list()
        actual_means_p2 = patient_2_data["rolling_mean_value"].to_list()

        # Check means with tolerance for floating point precision
        for actual, expected in zip(actual_means_p1, expected_means_patient_1):
            self.assertAlmostEqual(actual, expected, places=5)

        for actual, expected in zip(actual_means_p2, expected_means_patient_2):
            self.assertAlmostEqual(actual, expected, places=5)

        # Test rolling max/min
        expected_max_p1 = [10.0, 20.0, 30.0, 40.0]
        expected_min_p1 = [10.0, 10.0, 10.0, 10.0]

        actual_max_p1 = patient_1_data["rolling_max_value"].to_list()
        actual_min_p1 = patient_1_data["rolling_min_value"].to_list()

        self.assertEqual(actual_max_p1, expected_max_p1)
        self.assertEqual(actual_min_p1, expected_min_p1)

    def test_rolling_features_windowed_calculations(self):
        """Test rolling features with fixed window size."""
        result = rolling_features(
            self.simple_df,
            id_col="id",
            clock_col="clock",
            cols=["value"],
            rolling_window_size=2,  # 2-element rolling window
            risk_threshold=15.0,
        )

        patient_1_data = result.filter(pl.col("id") == 1).sort("clock")

        # With window size 2: [10], [10,20], [20,30], [30,40]
        expected_means = [10.0, 15.0, 25.0, 35.0]
        actual_means = patient_1_data["rolling_mean_value"].to_list()

        for actual, expected in zip(actual_means, expected_means):
            self.assertAlmostEqual(actual, expected, places=5)

    def test_rolling_features_threshold_counting(self):
        """Test threshold-based feature calculations."""
        result = rolling_features(
            self.simple_df,
            id_col="id",
            clock_col="clock",
            cols=["value"],
            rolling_window_size=None,
            risk_threshold=15.0,
        )

        patient_1_data = result.filter(pl.col("id") == 1).sort("clock")

        # Values: [10, 20, 30, 40], threshold=15
        # Above threshold: [False, True, True, True]
        # Cumulative counts: [0, 1, 2, 3]
        expected_above_threshold = [0, 1, 2, 3]
        actual_above_threshold = patient_1_data[
            "rolling_above_threshold_count_value"
        ].to_list()

        self.assertEqual(actual_above_threshold, expected_above_threshold)

    def test_rolling_features_with_nulls(self):
        """Test rolling features with null values."""
        df_with_nulls = pl.DataFrame(
            {
                "id": [1, 1, 1, 1],
                "clock": [0, 1, 2, 3],
                "value": [10.0, None, 30.0, 40.0],
            }
        )

        result = rolling_features(
            df_with_nulls,
            id_col="id",
            clock_col="clock",
            cols=["value"],
            rolling_window_size=None,
        )

        # Check null count feature
        expected_null_counts = [0, 1, 1, 1]  # Cumulative null counts
        actual_null_counts = result["rolling_null_count_value"].to_list()
        self.assertEqual(actual_null_counts, expected_null_counts)

        # Check null rate feature
        expected_null_rates = [0.0, 0.5, 1 / 3, 0.25]  # Cumulative null rates
        actual_null_rates = result["rolling_null_rate_value"].to_list()

        for actual, expected in zip(actual_null_rates, expected_null_rates):
            self.assertAlmostEqual(actual, expected, places=5)

    def test_rolling_features_single_patient_no_id(self):
        """Test rolling features with single patient (no ID column)."""
        single_patient_df = self.simple_df.filter(pl.col("id") == 1).drop("id")

        result = rolling_features(
            single_patient_df,
            id_col="id",  # Will be auto-generated
            clock_col="clock",
            cols=["value"],
        )

        # Should work without explicit ID column
        self.assertEqual(len(result), len(single_patient_df))
        self.assertIn("rolling_mean_value", result.columns)
        # ID column should not be in output since it was auto-generated
        self.assertNotIn("id", result.columns)

    def test_rolling_auc_basic_calculation(self):
        """Test area under curve calculation with known geometric shapes."""
        result = rolling_area_under_the_curve(
            self.auc_test_df,
            id_col="id",
            clock_col="clock",
            cols=["value"],
            rolling_window_size=None,
        )

        # Manual AUC calculation for verification:
        # Trapezoids: (10+20)/2 * 10 = 150, (20+10)/2 * 10 = 150, (10+30)/2 * 10 = 200
        # Rolling AUC: [0, 150, 300, 500]
        expected_auc = [0.0, 150.0, 300.0, 500.0]
        actual_auc = result["rolling_auc_value"].to_list()

        for actual, expected in zip(actual_auc, expected_auc):
            self.assertAlmostEqual(actual, expected, places=5)

    def test_rolling_auc_with_interpolation(self):
        """Test AUC calculation with null values that require interpolation."""
        df_with_nulls = pl.DataFrame(
            {
                "id": [1, 1, 1, 1],
                "clock": [0, 10, 20, 30],
                "value": [10.0, None, 20.0, 30.0],  # Null at t=10
            }
        )

        result = rolling_area_under_the_curve(
            df_with_nulls, id_col="id", clock_col="clock", cols=["value"]
        )

        # Should interpolate: t=10 gets value 15.0 (linear interpolation between 10 and 20)
        # AUC calculation proceeds with interpolated values
        self.assertEqual(len(result), len(df_with_nulls))
        self.assertIn("rolling_auc_value", result.columns)

        # No null values should remain in the AUC results
        self.assertEqual(result["rolling_auc_value"].null_count(), 0)

    def test_rolling_auc_windowed(self):
        """Test AUC calculation with rolling window."""
        result = rolling_area_under_the_curve(
            self.auc_test_df,
            id_col="id",
            clock_col="clock",
            cols=["value"],
            rolling_window_size=2,  # 2-element window
        )

        # With window size 2, only considers last 2 partial areas
        # Expected: [0, 150, 150, 200] (only last 2 trapezoids in each window)
        expected_windowed_auc = [0.0, 150.0, 300.0, 350.0]
        actual_auc = result["rolling_auc_value"].to_list()

        for actual, expected in zip(actual_auc, expected_windowed_auc):
            self.assertAlmostEqual(actual, expected, places=5)

    def test_calculate_recovery_times_basic(self):
        """Test recovery time calculation with known pattern."""
        result = calculate_recovery_times(
            self.recovery_test_df,
            id_col="id",
            clock_col="clock",
            cols=["value"],
            risk_threshold=0.5,
        )

        # Pattern analysis: 0.3(normal) -> 0.8(above) -> 0.9(above) -> 0.2(normal) -> 0.7(above) -> 0.1(normal) -> 0.9(above)
        # Recovery periods: t1-t3 (2 units), t4-t5 (1 unit)
        # Mean recovery time: (2 + 1) / 2 = 1.5
        # Recovery count: 2

        self.assertEqual(len(result), 1)  # One result per column

        recovery_data = result.row(0, named=True)
        self.assertEqual(recovery_data["id"], 1)
        self.assertEqual(recovery_data["column_name"], "value")
        self.assertAlmostEqual(recovery_data["mean_recovery_time"], 1.5, places=5)
        self.assertEqual(recovery_data["recovery_count"], 2)
        self.assertAlmostEqual(
            recovery_data["total_above_threshold_time"], 3.0, places=5
        )  # 2 + 1

    def test_calculate_recovery_times_no_recovery(self):
        """Test recovery time calculation when no recovery occurs."""
        no_recovery_df = pl.DataFrame(
            {
                "id": [1, 1, 1],
                "clock": [0, 1, 2],
                "value": [0.8, 0.9, 0.7],  # All above threshold=0.5, no recovery
            }
        )

        result = calculate_recovery_times(
            no_recovery_df,
            id_col="id",
            clock_col="clock",
            cols=["value"],
            risk_threshold=0.5,
        )

        # No recovery events, should return empty result
        self.assertEqual(len(result), 0)

    def test_calculate_recovery_times_multiple_patients(self):
        """Test recovery time calculation with multiple patients."""
        multi_patient_df = pl.DataFrame(
            {
                "id": [1, 1, 1, 2, 2, 2, 2],
                "clock": [0, 1, 2, 0, 1, 2, 3],
                "value": [0.3, 0.8, 0.2, 0.8, 0.9, 0.1, 0.8],  # threshold=0.5
            }
        )

        result = calculate_recovery_times(
            multi_patient_df,
            id_col="id",
            clock_col="clock",
            cols=["value"],
            risk_threshold=0.5,
        )

        # Patient 1: recovery from t1 to t2 (1 unit)
        # Patient 2: recovery from t0 to t2 (2 units)
        self.assertEqual(len(result), 2)  # Two patients

        # Sort by patient ID for predictable testing
        result = result.sort("id")

        patient_1_data = result.filter(pl.col("id") == 1).row(0, named=True)
        patient_2_data = result.filter(pl.col("id") == 2).row(0, named=True)

        self.assertAlmostEqual(patient_1_data["mean_recovery_time"], 1.0, places=5)
        self.assertEqual(patient_1_data["recovery_count"], 1)

        self.assertAlmostEqual(patient_2_data["mean_recovery_time"], 2.0, places=5)
        self.assertEqual(patient_2_data["recovery_count"], 1)

    def test_features_with_example_dataframes(self):
        """Test feature functions with the predefined example DataFrames."""

        # Test with MISSING_DATA_DF
        result = rolling_features(
            EXAMPLES.MISSING_DATA_DF,
            id_col="patient_id",
            clock_col="clock",
            cols=["heart_rate"],
            rolling_window_size=3,
        )

        self.assertIsInstance(result, pl.DataFrame)
        self.assertIn("rolling_mean_heart_rate", result.columns)
        self.assertEqual(len(result), len(EXAMPLES.MISSING_DATA_DF))

        # Test with INTEGER_CLOCK_DF
        auc_result = rolling_area_under_the_curve(
            EXAMPLES.INTEGER_CLOCK_DF,
            id_col="patient_id",
            clock_col="clock",
            cols=["heart_rate", "temperature"],
        )

        self.assertIsInstance(auc_result, pl.DataFrame)
        self.assertIn("rolling_auc_heart_rate", auc_result.columns)
        self.assertIn("rolling_auc_temperature", auc_result.columns)

    def test_features_edge_cases(self):
        """Test feature functions with edge cases."""

        # Test with empty DataFrame
        empty_result = rolling_features(
            EXAMPLES.EMPTY_DF,
            id_col="patient_id",
            clock_col="clock",
            cols=["heart_rate"],
        )
        self.assertEqual(len(empty_result), 0)

        # Test with single row
        single_result = rolling_features(
            EXAMPLES.SINGLE_ROW_DF,
            id_col="patient_id",
            clock_col="clock",
            cols=["heart_rate"],
        )
        self.assertEqual(len(single_result), 1)
        self.assertIn("rolling_mean_heart_rate", single_result.columns)

        # Single row should have mean equal to the value itself
        expected_value = EXAMPLES.SINGLE_ROW_DF["heart_rate"][0]
        actual_mean = single_result["rolling_mean_heart_rate"][0]
        self.assertAlmostEqual(actual_mean, expected_value, places=5)

    def test_features_with_extreme_values(self):
        """Test feature calculations with extreme values."""
        result = rolling_features(
            EXAMPLES.EXTREME_VALUES_DF,
            id_col="patient_id",
            clock_col="clock",
            cols=["heart_rate", "temperature"],
            rolling_window_size=None,
        )

        self.assertIsInstance(result, pl.DataFrame)
        # Should handle extreme values without crashing
        self.assertEqual(len(result), len(EXAMPLES.EXTREME_VALUES_DF))

        # Check that calculations complete
        self.assertIn("rolling_mean_heart_rate", result.columns)
        self.assertIn("rolling_max_temperature", result.columns)

    def test_features_column_selection(self):
        """Test feature extraction with specific column selection."""
        result = rolling_features(
            EXAMPLES.MISSING_DATA_DF,
            id_col="patient_id",
            clock_col="clock",
            cols=["heart_rate"],  # Only extract features for heart_rate
            rolling_window_size=None,  # Across the entire dataset
        )
        # Should only have heart_rate features, not other vital signs
        heart_rate_features = [col for col in result.columns if "heart_rate" in col]
        systolic_bp_features = [col for col in result.columns if "systolic_bp" in col]

        self.assertTrue(len(heart_rate_features) > 0)
        self.assertEqual(
            len(systolic_bp_features), 1
        )  # Only systolic_bp should be present, as the original DF is included in the results

    def test_error_handling_missing_clock(self):
        """Test error handling when clock column is missing."""
        df_no_clock = EXAMPLES.SINGLE_ROW_DF.drop("clock")

        with self.assertRaises(ValueError) as context:
            rolling_features(df_no_clock, id_col="patient_id", clock_col="clock")

        self.assertIn("Column 'clock' must be present", str(context.exception))

    def test_exponentially_weighted_mean(self):
        """Test exponentially weighted mean calculation."""
        result = rolling_features(
            self.simple_df,
            id_col="id",
            clock_col="clock",
            cols=["value"],
            exponentially_weighted_mean_alpha=0.5,  # Test with specific alpha
        )

        # Should have EWM features
        self.assertIn("ewm_value", result.columns)

        # EWM should be different from regular rolling mean
        patient_1_data = result.filter(pl.col("id") == 1).sort("clock")
        ewm_values = patient_1_data["ewm_value"].to_list()
        rolling_mean_values = patient_1_data["rolling_mean_value"].to_list()

        # At least some values should be different (except possibly the first), more detailed tests are neglected here as we expect polars EWM to be correct
        differences = [
            abs(ewm - rm) for ewm, rm in zip(ewm_values[1:], rolling_mean_values[1:])
        ]
        self.assertTrue(any(diff > 0.001 for diff in differences))

    def test_coefficient_of_variation(self):
        """Test coefficient of variation calculation."""
        result = rolling_features(
            self.simple_df, id_col="id", clock_col="clock", cols=["value"]
        )

        self.assertIn("rolling_cv_value", result.columns)

        # CV should be std/mean
        patient_1_data = result.filter(pl.col("id") == 1).sort("clock")
        cv_values = patient_1_data["rolling_cv_value"].to_list()
        std_values = patient_1_data["rolling_std_value"].to_list()
        mean_values = patient_1_data["rolling_mean_value"].to_list()

        # Check CV calculation (avoid division by zero)
        for i, (cv, std, mean) in enumerate(zip(cv_values, std_values, mean_values)):
            if mean != 0 and cv and std:
                expected_cv = std / abs(mean)
                self.assertAlmostEqual(cv, expected_cv, places=5)


if __name__ == "__main__":
    unittest.main()
