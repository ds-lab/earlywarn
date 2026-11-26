import unittest
import polars as pl
import pandas as pd
import warnings
from earlywarn.preprocessing.validation import validate_input_data
from earlywarn.rulesets.config_loader import _load_ruleset_config
from earlywarn.params import EXAMPLES


class TestValidation(unittest.TestCase):
    """Comprehensive test suite for input data validation using diverse test DataFrames."""

    def setUp(self):
        """Set up test parameters with real and mock rulesets."""
        # Real MEWS ruleset for comprehensive testing
        self.mews_ruleset_name = "MEWS"
        self.mews_ruleset_definition = _load_ruleset_config("MEWS")
        
        # Mock ruleset for controlled testing
        self.mock_ruleset_name = "test_ruleset"
        self.mock_ruleset_definition = {
            "heart_rate": {"threshold": 100, "max_score": 3},
            "respiratory_rate": {"threshold": 20, "max_score": 3},
            "systolic_bp": {"threshold": 120, "max_score": 3},
            "temperature": {"threshold": 37, "max_score": 2},
            "oxygen_saturation": {"threshold": 95, "max_score": 3},
            "avpu": {"max_score": 3},
            "consciousness": {"max_score": 2},
            "inspired_o2": {"max_score": 1},
        }
        
        # Common aliases for testing
        self.aliases = {
            "id": "patient_id",
            "heart_rate": "hr",
            "respiratory_rate": "rr",
            "systolic_bp": "bp_sys",
            "temperature": "temp",
            "clock": "timestamp"
        }

    def test_validate_normal_data_mews_ruleset(self):
        """Test validation with normal data using real MEWS ruleset."""
        # Use missing data example as it has all required MEWS parameters
        validated_df = validate_input_data(
            EXAMPLES.MISSING_DATA_DF,
            self.mews_ruleset_name,
            self.mews_ruleset_definition,
            strict=False,
            aliases={"id": "patient_id"},
            suppress_warnings=True
        )
        
        self.assertIsInstance(validated_df, pl.DataFrame)
        self.assertEqual(len(validated_df), len(EXAMPLES.MISSING_DATA_DF))
        # Check that all original columns are preserved
        for col in EXAMPLES.MISSING_DATA_DF.columns:
            if col != "patient_id":  # patient_id gets renamed to id
                self.assertIn(col, validated_df.columns)
        self.assertIn("id", validated_df.columns)

    def test_validate_with_aliases(self):
        """Test validation with column name aliases."""
        validated_df = validate_input_data(
            EXAMPLES.ALIAS_TEST_DF,
            self.mews_ruleset_name,
            self.mews_ruleset_definition,
            strict=False,
            aliases=self.aliases,
            suppress_warnings=True
        )
        
        self.assertIsInstance(validated_df, pl.DataFrame)
        # Original names should be replaced with aliases
        self.assertNotIn("hr", validated_df.columns)
        self.assertNotIn("bp_sys", validated_df.columns)
        self.assertNotIn("temp", validated_df.columns)
        self.assertIn("heart_rate", validated_df.columns)
        self.assertIn("systolic_bp", validated_df.columns)
        self.assertIn("temperature", validated_df.columns)

    def test_validate_missing_required_columns_non_strict(self):
        """Test validation with missing required columns in non-strict mode."""
        # Create DataFrame with only some required columns
        incomplete_df = EXAMPLES.SINGLE_ROW_DF.select(["heart_rate", "clock"])
        
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            
            validated_df = validate_input_data(
                incomplete_df,
                self.mews_ruleset_name,
                self.mews_ruleset_definition,
                strict=False,
                suppress_warnings=False
            )
            
            self.assertIsInstance(validated_df, pl.DataFrame)
            # Should complete successfully even with missing columns

    def test_validate_missing_required_columns_strict(self):
        """Test validation with missing required columns in strict mode."""
        incomplete_df = EXAMPLES.SINGLE_ROW_DF.select(["heart_rate", "clock"])
        
        with self.assertRaises(ValueError):
            validate_input_data(
                incomplete_df,
                self.mews_ruleset_name,
                self.mews_ruleset_definition,
                strict=True,
                suppress_warnings=True
            )

    def test_validate_invalid_data_types(self):
        """Test validation with invalid data types."""
        # Create DataFrame with wrong data types
        invalid_types_df = pl.DataFrame({
            "patient_id": [1, 2],
            "heart_rate": ["80", "90"],  # String instead of numeric
            "systolic_bp": [110.5, 120.3],  # Valid numeric
            "temperature": [36.5, 37.0],  # Valid numeric
            "clock": ["2023-01-01 12:00:00", "2023-01-01 12:15:00"]
        }).with_columns(
            pl.col("clock").str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S")
        )
        
        with self.assertRaises(TypeError):
            validate_input_data(
                invalid_types_df,
                self.mews_ruleset_name,
                self.mews_ruleset_definition,
                strict=False,
                aliases={"id": "patient_id"}
            )

    def test_validate_pandas_input(self):
        """Test validation with pandas DataFrame input."""
        pandas_df = EXAMPLES.SINGLE_ROW_DF.to_pandas()
        
        validated_df = validate_input_data(
            pandas_df,
            self.mews_ruleset_name,
            self.mews_ruleset_definition,
            aliases={"id": "patient_id"},
            suppress_warnings=True
        )
        
        self.assertIsInstance(validated_df, pl.DataFrame)
        self.assertEqual(len(validated_df), 1)

    def test_validate_dict_input(self):
        """Test validation with dictionary input."""
        dict_data = {
            "patient_id": [1],
            "heart_rate": [80],
            "systolic_bp": [120],
            "temperature": [36.5],
            "clock": ["2023-01-01 12:00:00"]
        }
        
        validated_df = validate_input_data(
            dict_data,
            self.mews_ruleset_name,
            self.mews_ruleset_definition,
            aliases={"id": "patient_id"},
            suppress_warnings=True
        )
        
        self.assertIsInstance(validated_df, pl.DataFrame)
        self.assertEqual(len(validated_df), 1)

    def test_validate_empty_dataframe(self):
        """Test validation with empty DataFrame."""
        validated_df = validate_input_data(
            EXAMPLES.EMPTY_DF,
            self.mews_ruleset_name,
            self.mews_ruleset_definition,
            aliases={"id": "patient_id"},
            suppress_warnings=True
        )
        
        self.assertIsInstance(validated_df, pl.DataFrame)
        self.assertEqual(len(validated_df), 0)

    def test_validate_extreme_values(self):
        """Test validation with extreme but valid numeric values."""
        validated_df = validate_input_data(
            EXAMPLES.EXTREME_VALUES_DF,
            self.mews_ruleset_name,
            self.mews_ruleset_definition,
            strict=False,
            aliases={"id": "patient_id"},
            suppress_warnings=True
        )
        
        self.assertIsInstance(validated_df, pl.DataFrame)
        # Extreme values should pass type validation
        self.assertEqual(len(validated_df), len(EXAMPLES.EXTREME_VALUES_DF))

    def test_validate_all_null_parameters(self):
        """Test validation with parameters that are all null."""
        validated_df = validate_input_data(
            EXAMPLES.ALL_NULL_PARAMS_DF,
            self.mews_ruleset_name,
            self.mews_ruleset_definition,
            strict=False,
            aliases={"id": "patient_id"},
            suppress_warnings=True
        )
        
        self.assertIsInstance(validated_df, pl.DataFrame)
        # Null values should pass validation
        self.assertEqual(len(validated_df), len(EXAMPLES.ALL_NULL_PARAMS_DF))

    def test_validate_integer_clock(self):
        """Test validation with integer clock values."""
        validated_df = validate_input_data(
            EXAMPLES.INTEGER_CLOCK_DF,
            self.mews_ruleset_name,
            self.mews_ruleset_definition,
            aliases={"id": "patient_id"},
            suppress_warnings=True
        )
        
        self.assertIsInstance(validated_df, pl.DataFrame)
        # Integer clock should be valid
        self.assertIn("clock", validated_df.columns)

    def test_validate_single_patient_no_id(self):
        """Test validation with single patient data (no ID column)."""
        validated_df = validate_input_data(
            EXAMPLES.SINGLE_PATIENT_DF,
            self.mews_ruleset_name,
            self.mews_ruleset_definition,
            suppress_warnings=True
        )
        
        self.assertIsInstance(validated_df, pl.DataFrame)
        # Should work even without ID column
        self.assertEqual(len(validated_df), len(EXAMPLES.SINGLE_PATIENT_DF))

    def test_validate_extra_columns(self):
        """Test validation with extra unexpected columns."""
        # Add extra columns to existing data
        df_with_extra = EXAMPLES.SINGLE_ROW_DF.with_columns([
            pl.lit("extra_value").alias("unexpected_column"),
            pl.lit(42).alias("another_extra_column")
        ])
        
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            
            validated_df = validate_input_data(
                df_with_extra,
                self.mews_ruleset_name,
                self.mews_ruleset_definition,
                aliases={"id": "patient_id"},
                suppress_warnings=False
            )
            
            self.assertIsInstance(validated_df, pl.DataFrame)
            # Extra columns should be preserved
            self.assertIn("unexpected_column", validated_df.columns)
            self.assertIn("another_extra_column", validated_df.columns)

    def test_validate_invalid_input_type(self):
        """Test validation with invalid input type."""
        with self.assertRaises(TypeError):
            validate_input_data(
                "invalid_input",  # String instead of DataFrame
                self.mews_ruleset_name,
                self.mews_ruleset_definition,
                suppress_warnings=True
            )
        
        with self.assertRaises(TypeError):
            validate_input_data(
                [1, 2, 3],  # List instead of DataFrame
                self.mews_ruleset_name,
                self.mews_ruleset_definition,
                suppress_warnings=True
            )

    def test_validate_suppress_warnings(self):
        """Test validation with warnings suppressed."""
        incomplete_df = EXAMPLES.SINGLE_ROW_DF.select(["heart_rate", "clock"])
        
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            
            validated_df = validate_input_data(
                incomplete_df,
                self.mews_ruleset_name,
                self.mews_ruleset_definition,
                strict=False,
                suppress_warnings=True  # Should suppress warnings
            )
            
            self.assertIsInstance(validated_df, pl.DataFrame)
            # No specific assertion for warnings as they're suppressed

    def test_validate_boolean_fields(self):
        """Test validation with boolean fields."""
        # Create DataFrame with boolean field
        df_with_boolean = pl.DataFrame({
            "patient_id": [1, 2],
            "heart_rate": [80, 90],
            "systolic_bp": [120, 130],
            "temperature": [36.5, 37.0],
            "inspired_o2": [True, False],  # Boolean field
            "clock": ["2023-01-01 12:00:00", "2023-01-01 12:15:00"]
        }).with_columns(
            pl.col("clock").str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S")
        )
        
        validated_df = validate_input_data(
            df_with_boolean,
            self.mock_ruleset_name,
            self.mock_ruleset_definition,
            aliases={"id": "patient_id"},
            suppress_warnings=True
        )
        
        self.assertIsInstance(validated_df, pl.DataFrame)
        self.assertIn("inspired_o2", validated_df.columns)
        self.assertEqual(validated_df["inspired_o2"].dtype, pl.Boolean)

    def test_validate_string_fields(self):
        """Test validation with string categorical fields."""
        # Create DataFrame with string categorical field
        df_with_strings = pl.DataFrame({
            "patient_id": [1, 2, 3],
            "heart_rate": [80, 90, 100],
            "systolic_bp": [120, 130, 140],
            "temperature": [36.5, 37.0, 37.5],
            "avpu": ["alert", "voice", "pain"],  # String categorical field
            "consciousness": ["alert", "drowsy", "unconscious"],  # Another string field
            "clock": ["2023-01-01 12:00:00", "2023-01-01 12:15:00", "2023-01-01 12:30:00"]
        }).with_columns(
            pl.col("clock").str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S")
        )
        
        validated_df = validate_input_data(
            df_with_strings,
            self.mock_ruleset_name,
            self.mock_ruleset_definition,
            aliases={"id": "patient_id"},
            suppress_warnings=True
        )
        
        self.assertIsInstance(validated_df, pl.DataFrame)
        self.assertIn("avpu", validated_df.columns)
        self.assertIn("consciousness", validated_df.columns)
        self.assertEqual(validated_df["avpu"].dtype, pl.Utf8)

    def test_validate_mixed_data_types_invalid_boolean(self):
        """Test validation with invalid boolean field types."""
        df_invalid_boolean = pl.DataFrame({
            "patient_id": [1, 2],
            "heart_rate": [80, 90],
            "inspired_o2": ["yes", "no"],  # String instead of boolean
            "clock": ["2023-01-01 12:00:00", "2023-01-01 12:15:00"]
        }).with_columns(
            pl.col("clock").str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S")
        )
        
        with self.assertRaises(TypeError):
            validate_input_data(
                df_invalid_boolean,
                self.mock_ruleset_name,
                self.mock_ruleset_definition,
                aliases={"id": "patient_id"},
                suppress_warnings=True
            )

    def test_validate_duplicate_timestamps(self):
        """Test validation with duplicate timestamps."""
        # This should pass validation as duplicates are a data quality issue, not a type issue
        validated_df = validate_input_data(
            EXAMPLES.DUPLICATE_TIMESTAMPS_DF,
            self.mews_ruleset_name,
            self.mews_ruleset_definition,
            aliases={"id": "patient_id"},
            suppress_warnings=True
        )
        
        self.assertIsInstance(validated_df, pl.DataFrame)
        self.assertEqual(len(validated_df), len(EXAMPLES.DUPLICATE_TIMESTAMPS_DF))


if __name__ == "__main__":
    unittest.main()
