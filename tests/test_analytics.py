import unittest
import polars as pl
from datetime import datetime, timedelta
from earlywarn.analytics.analyze_ews import (
    _build_duration_bin_expr,
    aggregate_to_missions,
    calculate_trigger_percentages,
    DURATION_BINS,
)



# =============================================================================
# Tests for _build_duration_bin_expr
# =============================================================================


class TestBuildDurationBinExpr(unittest.TestCase):
    """Test suite for _build_duration_bin_expr function."""

    def setUp(self):
        """Set up test data."""
        self.sample_duration_data = pl.DataFrame({
            "mission_id": ["M1", "M2", "M3", "M4", "M5", "M6"],
            "duration_minutes": [7.5, 15.0, 30.0, 60.0, 120.0, 3.0],
        })

    def test_bins_basic_categorization(self):
        """Test that durations are correctly categorized into bins."""
        expr = _build_duration_bin_expr("duration_minutes", DURATION_BINS)
        result = self.sample_duration_data.with_columns(expr)
        
        expected_bins = [
            "05-10 mins",   # 7.5
            "10-20 mins",   # 15.0
            "20-45 mins",   # 30.0
            "45-90 mins",   # 60.0
            "90+ mins",     # 120.0
            None,           # 3.0 (below minimum)
        ]
        
        self.assertEqual(result["duration_bin"].to_list(), expected_bins)

    def test_bins_boundary_values(self):
        """Test boundary conditions for duration bins."""
        df = pl.DataFrame({
            "duration_minutes": [5.0, 9.99, 10.0, 10.01, 20.0, 45.0, 90.0],
        })
        
        expr = _build_duration_bin_expr("duration_minutes", DURATION_BINS)
        result = df.with_columns(expr)
        
        expected = [
            "05-10 mins",   # 5.0 (min inclusive)
            "05-10 mins",   # 9.99
            "10-20 mins",   # 10.0 (boundary)
            "10-20 mins",   # 10.01
            "20-45 mins",   # 20.0 (boundary)
            "45-90 mins",   # 45.0 (boundary)
            "90+ mins",     # 90.0 (boundary)
        ]
        
        self.assertEqual(result["duration_bin"].to_list(), expected)

    def test_bins_with_nulls(self):
        """Test handling of null duration values."""
        df = pl.DataFrame({
            "duration_minutes": [10.0, None, 30.0, None],
        })
        
        expr = _build_duration_bin_expr("duration_minutes", DURATION_BINS)
        result = df.with_columns(expr)
        
        self.assertEqual(result["duration_bin"][0], "10-20 mins")
        self.assertIsNone(result["duration_bin"][1])
        self.assertEqual(result["duration_bin"][2], "20-45 mins")
        self.assertIsNone(result["duration_bin"][3])

    def test_bins_custom_bins(self):
        """Test with custom bin definitions."""
        custom_bins = [
            (0, 30, "short"),
            (30, 60, "medium"),
            (60, float("inf"), "long"),
        ]
        
        df = pl.DataFrame({
            "duration_minutes": [10.0, 40.0, 100.0],
        })
        
        expr = _build_duration_bin_expr("duration_minutes", custom_bins)
        result = df.with_columns(expr)
        
        self.assertEqual(result["duration_bin"].to_list(), ["short", "medium", "long"])



# =============================================================================
# Tests for aggregate_to_missions
# =============================================================================


class TestAggregateToMissions(unittest.TestCase):
    """Test suite for aggregate_to_missions function."""

    def setUp(self):
        """Set up test data."""
        base_time = datetime(2024, 1, 1, 12, 0, 0)
        
        self.sample_scored_vitals = pl.DataFrame({
            "mission_id": ["M1", "M1", "M1", "M2", "M2", "M3", "M3", "M3"],
            "clock": [
                base_time,
                base_time + timedelta(minutes=5),
                base_time + timedelta(minutes=10),
                base_time,
                base_time + timedelta(minutes=15),
                base_time,
                base_time + timedelta(minutes=20),
                base_time + timedelta(minutes=30),
            ],
            "hr_score": [0, 1, 2, 0, 0, 1, 0, 3],
            "hr_dir": ["normal", "high", "high", "normal", "normal", "high", "normal", "high"],
            "sbp_score": [0, 0, 0, 2, 1, 0, 0, 0],
            "sbp_dir": ["normal", "normal", "normal", "low", "low", "normal", "normal", "normal"],
            "temp_score": [0, 0, 3, 0, 0, 0, 1, 0],
            "temp_dir": ["normal", "normal", "high", "normal", "normal", "normal", "high", "normal"],
        })

    def test_basic_aggregation(self):
        """Test basic mission-level aggregation."""
        # Add duration bin
        df = self.sample_scored_vitals.with_columns(
            pl.lit("10-20 mins").alias("duration_bin")
        )
        
        result = aggregate_to_missions(df, mission_col="mission_id", duration_col="clock")
        
        # Check structure
        self.assertIn("mission_id", result.columns)
        self.assertIn("duration_bin", result.columns)
        self.assertEqual(result.height, 3)  # 3 unique missions
        
        # Check that direction columns exist
        self.assertIn("hr_dir_low", result.columns)
        self.assertIn("hr_dir_high", result.columns)
        self.assertIn("hr_dir_triggered", result.columns)

    def test_directional_triggers(self):
        """Test that directional triggers are correctly aggregated."""
        df = self.sample_scored_vitals.with_columns(
            pl.lit("10-20 mins").alias("duration_bin")
        )
        
        result = aggregate_to_missions(df, mission_col="mission_id", duration_col="clock")
        
        # M1: hr has high triggers
        m1 = result.filter(pl.col("mission_id") == "M1")
        self.assertTrue(m1["hr_dir_high"][0])
        self.assertFalse(m1["hr_dir_low"][0])
        self.assertTrue(m1["hr_dir_triggered"][0])
        
        # M2: sbp has low triggers
        m2 = result.filter(pl.col("mission_id") == "M2")
        self.assertTrue(m2["sbp_dir_low"][0])
        self.assertFalse(m2["sbp_dir_high"][0])
        self.assertTrue(m2["sbp_dir_triggered"][0])

    def test_score_triggers(self):
        """Test that score triggers are correctly aggregated."""
        df = self.sample_scored_vitals.with_columns(
            pl.lit("10-20 mins").alias("duration_bin")
        )
        
        result = aggregate_to_missions(df, mission_col="mission_id", duration_col="clock")
        
        # M1: hr_score has 0, 1, 2
        m1 = result.filter(pl.col("mission_id") == "M1")
        self.assertTrue(m1["hr_score_normal"][0])
        self.assertTrue(m1["hr_score_1"][0])
        self.assertTrue(m1["hr_score_2"][0])
        self.assertFalse(m1["hr_score_3"][0])
        
        # M3: hr_score has 1, 0, 3
        m3 = result.filter(pl.col("mission_id") == "M3")
        self.assertTrue(m3["hr_score_normal"][0])
        self.assertTrue(m3["hr_score_1"][0])
        self.assertTrue(m3["hr_score_3"][0])

    def test_multiple_duration_bins(self):
        """Test aggregation with multiple duration bins per mission."""
        df = pl.DataFrame({
            "mission_id": ["M1", "M1", "M2", "M2"],
            "duration_bin": ["05-10 mins", "05-10 mins", "10-20 mins", "20-45 mins"],
            "hr_dir": ["high", "normal", "low", "normal"],
            "hr_score": [2, 0, 1, 0],
        })
        
        result = aggregate_to_missions(df, mission_col="mission_id", duration_col="clock")
        
        # M1 should have 1 row (same duration bin)
        m1_rows = result.filter(pl.col("mission_id") == "M1").height
        self.assertEqual(m1_rows, 1)
        
        # M2 should have 2 rows (different duration bins)
        m2_rows = result.filter(pl.col("mission_id") == "M2").height
        self.assertEqual(m2_rows, 2)

    def test_empty_dataframe(self):
        """Test with empty input DataFrame."""
        df = pl.DataFrame({
            "mission_id": [],
            "duration_bin": [],
            "hr_dir": [],
            "hr_score": [],
        })
        
        result = aggregate_to_missions(df, mission_col="mission_id", duration_col="clock")
        
        self.assertEqual(result.height, 0)
        self.assertIn("mission_id", result.columns)
        self.assertIn("duration_bin", result.columns)



# =============================================================================
# Tests for calculate_trigger_percentages
# =============================================================================


class TestCalculateTriggerPercentages(unittest.TestCase):
    """Test suite for calculate_trigger_percentages function."""

    def setUp(self):
        """Set up test data."""
        self.sample_mission_aggregated = pl.DataFrame({
            "mission_id": ["M1", "M2", "M3", "M4", "M5"],
            "duration_bin": ["05-10 mins", "10-20 mins", "20-45 mins", "45-90 mins", "90+ mins"],
            "hr_dir_low": [False, False, True, False, True],
            "hr_dir_high": [True, False, True, True, False],
            "hr_dir_triggered": [True, False, True, True, True],
            "sbp_dir_low": [False, True, False, False, False],
            "sbp_dir_high": [False, False, True, False, False],
            "sbp_dir_triggered": [False, True, True, False, False],
            "hr_score_normal": [True, True, False, False, False],
            "hr_score_1": [True, False, True, True, False],
            "hr_score_2": [False, False, True, False, True],
            "hr_score_3": [False, False, False, True, True],
        })

    def test_basic_percentage_calculation(self):
        """Test basic percentage calculations."""
        result = calculate_trigger_percentages(
            self.sample_mission_aggregated,
            group_col="duration_bin",
            mode="a"
        )
        
        # Check structure
        self.assertIn("duration_bin", result.columns)
        self.assertIn("count", result.columns)
        self.assertEqual(result.height, 5)  # 5 duration bins

    def test_mode_d_directional(self):
        """Test directional mode (mode='d')."""
        result = calculate_trigger_percentages(
            self.sample_mission_aggregated,
            group_col="duration_bin",
            mode="d"
        )
        
        # Should have directional percentage columns
        self.assertIn("hr_dir_low_pct", result.columns)
        self.assertIn("hr_dir_high_pct", result.columns)
        self.assertNotIn("hr_dir_triggered_pct", result.columns)  # Not in mode 'd'
        
        # Check that percentages are calculated
        self.assertTrue(all(result["count"] > 0))

    def test_mode_s_score(self):
        """Test score mode (mode='s')."""
        result = calculate_trigger_percentages(
            self.sample_mission_aggregated,
            group_col="duration_bin",
            mode="s"
        )
        
        # Should have score percentage columns
        self.assertIn("hr_score_1_pct", result.columns)
        self.assertIn("hr_score_2_pct", result.columns)
        self.assertIn("hr_score_3_pct", result.columns)
        self.assertNotIn("hr_score_normal_pct", result.columns)  # Not in mode 's'

    def test_percentage_values(self):
        """Test that percentage values are correctly calculated."""
        df = pl.DataFrame({
            "duration_bin": ["05-10 mins"] * 4,
            "hr_dir_low": [True, False, True, False],
            "hr_dir_high": [False, True, False, False],
            "hr_dir_normal": [False, False, True, True],
        })
        
        result = calculate_trigger_percentages(df, group_col="duration_bin", mode="d")
        
        # 2 out of 4 are low = 50%
        self.assertEqual(result["hr_dir_low_pct"][0], 50.0)
        # 1 out of 4 are high = 25%
        self.assertEqual(result["hr_dir_high_pct"][0], 25.0)
        # 2 out of 4 are normal = 50%
        self.assertEqual(result["hr_dir_normal_pct"][0], 50.0)

    def test_grouped_by_custom_column(self):
        """Test grouping by a custom column."""
        df = pl.DataFrame({
            "hospital": ["A", "A", "B", "B"],
            "duration_bin": ["05-10 mins"] * 4,
            "hr_dir_low": [True, False, True, True],
            "hr_dir_high": [False, True, False, False],
        })
        
        result = calculate_trigger_percentages(df, group_col="hospital", mode="d")
        
        self.assertEqual(result.height, 2)  # 2 hospitals
        self.assertIn("hospital", result.columns)
        
        # Hospital A: 1/2 = 50% low
        hospital_a = result.filter(pl.col("hospital") == "A")
        self.assertEqual(hospital_a["hr_dir_low_pct"][0], 50.0)
        
        # Hospital B: 2/2 = 100% low
        hospital_b = result.filter(pl.col("hospital") == "B")
        self.assertEqual(hospital_b["hr_dir_low_pct"][0], 100.0)

    def test_empty_groups(self):
        """Test with empty DataFrame."""
        df = pl.DataFrame({
            "duration_bin": [],
            "hr_dir_low": [],
            "hr_dir_high": [],
        })
        
        result = calculate_trigger_percentages(df, group_col="duration_bin", mode="d")
        
        self.assertEqual(result.height, 0)

    def test_rounding(self):
        """Test that percentages are rounded to 2 decimal places."""
        df = pl.DataFrame({
            "duration_bin": ["05-10 mins"] * 3,
            "hr_dir_low": [True, False, False],
            "hr_dir_high": [False, False, False],
        })
        
        result = calculate_trigger_percentages(df, group_col="duration_bin", mode="d")
        
        # 1/3 = 33.333...% should be rounded to 33.33%
        self.assertEqual(result["hr_dir_low_pct"][0], 33.33)



# =============================================================================
# Integration Tests
# =============================================================================


class TestIntegration(unittest.TestCase):
    """Integration tests for the full analysis pipeline."""

    def test_full_pipeline(self):
        """Test the complete analysis pipeline from raw vitals to percentages."""
        # Create sample data
        base_time = datetime(2024, 1, 1, 12, 0, 0)
        df = pl.DataFrame({
            "mission_id": ["M1", "M1", "M2", "M2", "M3", "M3"],
            "clock": [
                base_time,
                base_time + timedelta(minutes=8),
                base_time,
                base_time + timedelta(minutes=15),
                base_time,
                base_time + timedelta(minutes=50),
            ],
            "hr_score": [0, 2, 0, 1, 1, 3],
            "hr_dir": ["normal", "high", "normal", "high", "high", "high"],
            "sbp_score": [0, 0, 1, 2, 0, 0],
            "sbp_dir": ["normal", "normal", "low", "low", "normal", "normal"],
        })
        
        # Add duration
        df = df.with_columns(
            duration_minutes=(
                pl.col("clock").max().over("mission_id")
                - pl.col("clock").min().over("mission_id")
            ).dt.total_minutes()
        )
        
        # Add duration bins
        df = df.with_columns(_build_duration_bin_expr("duration_minutes", DURATION_BINS))
        
        # Aggregate to missions
        mission_df = aggregate_to_missions(df, mission_col="mission_id", duration_col="clock")
        
        # Calculate percentages
        result = calculate_trigger_percentages(mission_df, group_col="duration_bin", mode="d")
        
        # Verify results
        self.assertGreater(result.height, 0)
        self.assertIn("count", result.columns)
        self.assertIn("hr_dir_low_pct", result.columns)
        self.assertIn("hr_dir_high_pct", result.columns)

    def test_pipeline_with_missing_vitals(self):
        """Test pipeline with some missions having null values."""
        base_time = datetime(2024, 1, 1, 12, 0, 0)
        df = pl.DataFrame({
            "mission_id": ["M1", "M1", "M2", "M2"],
            "clock": [
                base_time,
                base_time + timedelta(minutes=10),
                base_time,
                base_time + timedelta(minutes=20),
            ],
            "hr_score": [0, 1, None, 2],
            "hr_dir": ["normal", "high", None, "high"],
        })
        
        df = df.with_columns(
            duration_minutes=(
                pl.col("clock").max().over("mission_id")
                - pl.col("clock").min().over("mission_id")
            ).dt.total_minutes()
        )
        
        df = df.with_columns(_build_duration_bin_expr("duration_minutes", DURATION_BINS))
        
        mission_df = aggregate_to_missions(df, mission_col="mission_id", duration_col="clock")
        result = calculate_trigger_percentages(mission_df, group_col="duration_bin", mode="d")
        
        self.assertGreater(result.height, 0)


if __name__ == "__main__":
    unittest.main()

