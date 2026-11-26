import unittest
import numpy as np
import polars as pl
import pandas as pd
import warnings
from earlywarn.scoring.batch_score import score
from earlywarn.scoring.ews import EWSScorer
from earlywarn.params import EXAMPLES


class TestEWSScoring(unittest.TestCase):
    """Comprehensive test suite for Early Warning Score (EWS) functionality using diverse test DataFrames."""

    def setUp(self):
        """Set up test parameters and aliases."""
        self.ruleset_name = "MEWS"
        self.aliases = {
            "id": "patient_id",
            "heart_rate": "hr",
            "systolic_bp": "bp_sys", 
            "temperature": "temp",
            "clock": "timestamp"
        }

    def test_batch_scoring_missing_data(self):
        """Test batch scoring with missing data using MISSING_DATA_DF."""
        scored_df = score(
            EXAMPLES.MISSING_DATA_DF,
            ruleset_name=self.ruleset_name,
            aliases={"id": "patient_id"},
            normalize=False,
            suppress_warnings=True
        )
        
        self.assertIsInstance(scored_df, pl.DataFrame)
        self.assertIn("MEWS_total_score", scored_df.columns)
        self.assertEqual(len(scored_df), len(EXAMPLES.MISSING_DATA_DF))
        
        # Check that scores are computed even with missing data
        total_scores = scored_df["MEWS_total_score"].to_list()
        self.assertTrue(any(score is not None for score in total_scores))

    def test_batch_scoring_integer_clock(self):
        """Test batch scoring with integer clock timestamps."""
        scored_df = score(
            EXAMPLES.INTEGER_CLOCK_DF,
            ruleset_name=self.ruleset_name,
            aliases={"id": "patient_id"},
            normalize=True,
            suppress_warnings=True
        )
        
        self.assertIsInstance(scored_df, pl.DataFrame)
        self.assertIn("MEWS_total_score", scored_df.columns)
        self.assertIn("MEWS_total_score_normalized", scored_df.columns)
        
        # Verify normalization worked
        normalized_scores = scored_df["MEWS_total_score_normalized"].drop_nulls()
        if len(normalized_scores) > 0:
            self.assertTrue(all(0 <= score <= 1 for score in normalized_scores))

    def test_batch_scoring_single_patient(self):
        """Test batch scoring with single patient data (no ID column)."""
        scored_df = score(
            EXAMPLES.SINGLE_PATIENT_DF,
            ruleset_name=self.ruleset_name,
            normalize=False,
            suppress_warnings=True
        )
        
        self.assertIsInstance(scored_df, pl.DataFrame)
        self.assertIn("MEWS_total_score", scored_df.columns)
        self.assertEqual(len(scored_df), len(EXAMPLES.SINGLE_PATIENT_DF))

    def test_batch_scoring_duplicate_timestamps(self):
        """Test batch scoring behavior with duplicate timestamps."""
        # This should succeed but may generate warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            
            scored_df = score(
                EXAMPLES.DUPLICATE_TIMESTAMPS_DF,
                ruleset_name=self.ruleset_name,
                aliases={"id": "patient_id"},
                suppress_warnings=True
            )
            
            self.assertIsInstance(scored_df, pl.DataFrame)
            self.assertIn("MEWS_total_score", scored_df.columns)

    def test_batch_scoring_empty_dataframe(self):
        """Test batch scoring with empty DataFrame."""
        scored_df = score(
            EXAMPLES.EMPTY_DF,
            ruleset_name=self.ruleset_name,
            aliases={"id": "patient_id"},
            suppress_warnings=True
        )
        
        self.assertIsInstance(scored_df, pl.DataFrame)
        self.assertEqual(len(scored_df), 0)

    def test_batch_scoring_single_row(self):
        """Test batch scoring with single row DataFrame."""
        scored_df = score(
            EXAMPLES.SINGLE_ROW_DF,
            ruleset_name=self.ruleset_name,
            aliases={"id": "patient_id"},
            suppress_warnings=True
        )
        
        self.assertIsInstance(scored_df, pl.DataFrame)
        self.assertIn("MEWS_total_score", scored_df.columns)
        self.assertEqual(len(scored_df), 1)

    def test_batch_scoring_extreme_values(self):
        """Test batch scoring with extreme vital sign values."""
        scored_df = score(
            EXAMPLES.EXTREME_VALUES_DF,
            ruleset_name=self.ruleset_name,
            aliases={"id": "patient_id"},
            strict=False,
            suppress_warnings=True
        )
        
        self.assertIsInstance(scored_df, pl.DataFrame)
        self.assertIn("MEWS_total_score", scored_df.columns)
        
        # Extreme values should still produce valid scores
        total_scores = scored_df["MEWS_total_score"].drop_nulls()
        self.assertTrue(len(total_scores) > 0)

    def test_batch_scoring_all_null_params(self):
        """Test batch scoring with parameters that are all null."""
        scored_df = score(
            EXAMPLES.ALL_NULL_PARAMS_DF,
            ruleset_name=self.ruleset_name,
            aliases={"id": "patient_id"},
            strict=False,
            suppress_warnings=True
        )
        
        self.assertIsInstance(scored_df, pl.DataFrame)
        self.assertIn("MEWS_total_score", scored_df.columns)
        
        # Should handle all-null parameters gracefully
        self.assertEqual(len(scored_df), len(EXAMPLES.ALL_NULL_PARAMS_DF))

    def test_batch_scoring_with_aliases(self):
        """Test batch scoring with column name aliases."""
        scored_df = score(
            EXAMPLES.ALIAS_TEST_DF,
            ruleset_name=self.ruleset_name,
            aliases=self.aliases,
            normalize=True,
            suppress_warnings=True
        )
        
        self.assertIsInstance(scored_df, pl.DataFrame)
        self.assertIn("MEWS_total_score", scored_df.columns)
        self.assertIn("MEWS_total_score_normalized", scored_df.columns)
        
        # Original column names should be preserved in output
        self.assertIn("hr", scored_df.columns)
        self.assertIn("bp_sys", scored_df.columns)

    def test_continuous_scorer_initialization(self):
        """Test EWSScorer initialization with various parameters."""
        # Basic initialization
        scorer1 = EWSScorer(ruleset_name=self.ruleset_name)
        self.assertEqual(scorer1.ruleset_name, self.ruleset_name)
        self.assertIsNotNone(scorer1.ruleset_definition)
        
        # Initialization with aliases and imputation
        scorer2 = EWSScorer(
            ruleset_name=self.ruleset_name,
            aliases=self.aliases,
            imputation_strategy="forward",
            normalize=True,
            suppress_warnings=True
        )
        self.assertEqual(scorer2.imputation_strategy, "forward")
        self.assertTrue(scorer2.normalize)

    def test_continuous_scorer_single_row(self):
        """Test EWSScorer with single row scoring."""
        scorer = EWSScorer(
            ruleset_name=self.ruleset_name,
            aliases={"id": "patient_id"},
            suppress_warnings=True
        )
        
        # Test with single patient data
        test_row = EXAMPLES.SINGLE_ROW_DF.row(0, named=True)
        result = scorer.score_row(test_row)
        
        self.assertIsInstance(result, dict)
        self.assertIn("MEWS_total_score", result)
        self.assertIn("patient_id", result)

    def test_continuous_scorer_forward_fill(self):
        """Test EWSScorer with forward fill imputation strategy."""
        scorer = EWSScorer(
            ruleset_name=self.ruleset_name,
            aliases={"id": "patient_id"},
            imputation_strategy="forward",
            suppress_warnings=True
        )
        
        # Simulate streaming data with missing values
        patient_data = [
            {"id": 1, "heart_rate": 80, "systolic_bp": 120, "temperature": 36.5},
            {"id": 1, "heart_rate": None, "systolic_bp": None, "temperature": 37.0},
            {"id": 1, "heart_rate": 90, "systolic_bp": None, "temperature": None},
        ]
        
        results = []
        for row in patient_data:
            result = scorer.score_row(row)
            results.append(result)
        
        # Check that forward fill worked
        self.assertIsNotNone(results[1]["heart_rate"])  # Should be filled from previous
        self.assertIsNotNone(results[2]["systolic_bp"])  # Should be filled from first row

    def test_continuous_scorer_batch_mode(self):
        """Test EWSScorer batch scoring method."""
        scorer = EWSScorer(
            ruleset_name=self.ruleset_name,
            aliases={"id": "patient_id"},
            normalize=True,
            suppress_warnings=True
        )
        
        result_df = scorer.score(EXAMPLES.MISSING_DATA_DF)
        
        self.assertIsInstance(result_df, pl.DataFrame)
        self.assertIn("MEWS_total_score", result_df.columns)
        self.assertIn("MEWS_total_score_normalized", result_df.columns)

    def test_pandas_dataframe_input(self):
        """Test scoring with pandas DataFrame input."""
        # Convert one of our test DataFrames to pandas
        pandas_df = EXAMPLES.SINGLE_ROW_DF.to_pandas()
        
        scored_df = score(
            pandas_df,
            ruleset_name=self.ruleset_name,
            aliases={"id": "patient_id"},
            suppress_warnings=True
        )
        
        self.assertIsInstance(scored_df, pd.DataFrame)
        self.assertIn("MEWS_total_score", scored_df.columns)

    def test_invalid_ruleset(self):
        """Test behavior with invalid ruleset name."""
        with self.assertRaises(ValueError):
            score(
                EXAMPLES.SINGLE_ROW_DF,
                ruleset_name="INVALID_RULESET",
                aliases={"id": "patient_id"},
                suppress_warnings=True
            )

    def test_strict_validation_mode(self):
        """Test strict validation mode with problematic data."""
        # Strict mode should be more restrictive with extreme values
        with self.assertRaises(Exception):
            score(
                EXAMPLES.EXTREME_VALUES_DF,
                ruleset_name=self.ruleset_name,
                aliases={"id": "patient_id"},
                strict=True,
                suppress_warnings=True
            )

    def test_out_of_order_timestamps(self):
        """Test handling of out-of-order timestamps."""
        scored_df = score(
            EXAMPLES.OUT_OF_ORDER_DF,
            ruleset_name=self.ruleset_name,
            aliases={"id": "patient_id"},
            suppress_warnings=True
        )
        
        self.assertIsInstance(scored_df, pl.DataFrame)
        self.assertIn("MEWS_total_score", scored_df.columns)
        # Data should be automatically sorted by the scoring function

    def test_large_time_gaps(self):
        """Test scoring with large time gaps between measurements."""
        scored_df = score(
            EXAMPLES.LARGE_TIME_GAPS_DF,
            ruleset_name=self.ruleset_name,
            aliases={"id": "patient_id"},
            suppress_warnings=True
        )
        
        self.assertIsInstance(scored_df, pl.DataFrame)
        self.assertIn("MEWS_total_score", scored_df.columns)
        self.assertEqual(len(scored_df), len(EXAMPLES.LARGE_TIME_GAPS_DF))

    def test_irregular_intervals(self):
        """Test scoring with irregular measurement intervals."""
        scored_df = score(
            EXAMPLES.IRREGULAR_INTERVALS_DF,
            ruleset_name=self.ruleset_name,
            aliases={"id": "patient_id"},
            suppress_warnings=True
        )
        
        self.assertIsInstance(scored_df, pl.DataFrame)
        self.assertIn("MEWS_total_score", scored_df.columns)
        self.assertEqual(len(scored_df), len(EXAMPLES.IRREGULAR_INTERVALS_DF))

    def test_scorer_state_isolation(self):
        """Test that EWSScorer maintains separate state for different patients for forward filling."""
        scorer = EWSScorer(
            ruleset_name=self.ruleset_name,
            imputation_strategy="forward",
            suppress_warnings=True
        )
        
        # Score data for patient 1
        p1_row1 = {"id": 1, "heart_rate": 80, "systolic_bp": 120}
        p1_row2 = {"id": 1, "heart_rate": None, "systolic_bp": None}
        
        # Score data for patient 2
        p2_row1 = {"id": 2, "heart_rate": None, "systolic_bp": None}
        
        result_p1_0 = scorer.score_row(p1_row1)
        result_p1_1 = scorer.score_row(p1_row2)
        
        result_p2 = scorer.score_row(p2_row1)
        
        # Due to forward filling patient 1 should get the same values as the first row
        self.assertEqual(result_p1_0["heart_rate"], result_p1_1["heart_rate"])
        self.assertEqual(result_p1_1["systolic_bp"], result_p1_1["systolic_bp"])
        
        # Due to the separate state for patient 2, it should not inherit values from patient 1 and have NaN values
        self.assertTrue(pd.isna(result_p2["heart_rate"]))
        self.assertTrue(pd.isna(result_p2["systolic_bp"]))
        
    def test_no_clock_column(self):
        """Test scoring with DataFrame that has all parameters but no clock column."""
        scored_df = score(
            EXAMPLES.NO_CLOCK_DF,
            ruleset_name=self.ruleset_name,
            aliases={"id": "patient_id"},
            suppress_warnings=True
        )
        self.assertIsInstance(scored_df, pl.DataFrame)
        self.assertIn("MEWS_total_score", scored_df.columns)
        self.assertEqual(len(scored_df), len(EXAMPLES.NO_CLOCK_DF))
        # Ensure that the clock column is not present in the output
        self.assertNotIn("clock", scored_df.columns)

if __name__ == "__main__":
    unittest.main()


class TestRangePrecision(unittest.TestCase):
    """Values with more decimals than the ruleset ranges still get a score."""

    def test_get_range_decimals(self):
        from earlywarn.rulesets.config_loader import (
            _load_ruleset_config,
            get_range_decimals,
        )

        cfg = _load_ruleset_config("NEWS")
        self.assertEqual(get_range_decimals(cfg["temperature"]), 1)
        self.assertEqual(get_range_decimals(cfg["oxygen_saturation"]), 2)
        self.assertEqual(get_range_decimals(cfg["heart_rate"]), 0)
        self.assertIsNone(get_range_decimals(cfg["avpu"]))

    def test_values_between_ranges_are_scored(self):
        from earlywarn.scoring.batch_score import _get_parameter_score
        from earlywarn.rulesets.config_loader import _load_ruleset_config

        cfg = _load_ruleset_config("NEWS")
        # NEWS temperature [36.1, 38.0] -> 0, [38.1, 39.0] -> 1; half-up
        self.assertEqual(_get_parameter_score(38.05, cfg["temperature"]), 1)
        self.assertEqual(_get_parameter_score(38.04, cfg["temperature"]), 0)
        # oxygen_saturation [92.0, 93.99] -> 2, [94.0, 95.99] -> 1
        self.assertEqual(_get_parameter_score(93.995, cfg["oxygen_saturation"]), 1)
        # heart_rate [51, 90] -> 0, [91, 110] -> 1
        self.assertEqual(_get_parameter_score(90.5, cfg["heart_rate"]), 1)
        self.assertEqual(_get_parameter_score(np.float32(90.4), cfg["heart_rate"]), 0)

    def test_score_observed_and_imputed_values_between_ranges(self):
        # MEWS temperature: [35, 38.4] -> 0, [38.5, 999] -> 2. Patient 1,
        # clock 1 is imputed by mean (38.45); patient 2 is observed with two
        # decimals (38.44).
        df = pl.DataFrame(
            {
                "id": [1, 1, 1, 2],
                "clock": [0, 1, 2, 3],
                "heart_rate": [80, 80, 80, 80],
                "respiratory_rate": [12, 12, 12, 12],
                "systolic_bp": [120, 120, 120, 120],
                "temperature": [38.4, None, 38.5, 38.44],
                "avpu": ["alert", "alert", "alert", "alert"],
            }
        )
        result = score(
            df,
            ruleset_name="MEWS",
            imputation_strategy="mean",
            add_directionality=True,
            suppress_warnings=True,
        ).sort("id", "clock")
        self.assertEqual(result["temperature"].to_list(), [0.0, 2.0, 2.0, 0.0])
        self.assertEqual(result["temperature_dir"][3], "normal")

    def test_continuous_scorer_rounds_to_range_precision(self):
        scorer = EWSScorer(ruleset_name="NEWS", suppress_warnings=True)
        result = scorer.score_row(
            {
                "id": 1,
                "clock": 0,
                "respiratory_rate": 16,
                "oxygen_saturation": 97.0,
                "systolic_bp": 120,
                "heart_rate": 70,
                "temperature": 38.05,
                "avpu": "alert",
            }
        )
        self.assertEqual(result["temperature"], 1)
