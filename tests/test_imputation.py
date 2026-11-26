import unittest
import polars as pl
import numpy as np

from earlywarn.preprocessing.imputation import (
    forward_fill,
    mean_fill,
    linear_fill,
    mice_fill,
    knn_fill,
    impute,
)


def _make_df():
    """Two-patient fixture with leading, interior, and trailing nulls."""
    return pl.DataFrame(
        {
            "id": [11, 11, 11, 11, 12, 12, 12],
            "clock": [0, 1, 2, 3, 0, 1, 2],
            # patient 11: leading null, interior null; patient 12: trailing null
            "heart_rate": [None, None, 115.0, 120.0, 130.0, None, 110.0],
            "respiratory_rate": [None, 4.0, None, 5.0, None, 6.0, 7.0],
            "temperature": [37.5, 38.0, None, 37.8, 36.5, 37.0, None],
            "systolic_bp": [90.0, 85.0, None, 80.0, 120.0, None, 115.0],
            "avpu": [None, "alert", "pain", None, "alert", "pain", None],
        }
    )


class TestLinearFill(unittest.TestCase):
    def setUp(self):
        self.df = _make_df()

    def test_interior_nulls_filled(self):
        result = linear_fill(self.df)
        # respiratory_rate for patient 11: [None, 4, None, 5] -> interior null at index 2 filled
        p11 = result.filter(pl.col("id") == 11)
        rr = p11["respiratory_rate"].to_list()
        self.assertIsNotNone(rr[2], "Interior null should be filled by interpolation")

    def test_leading_nulls_filled(self):
        result = linear_fill(self.df)
        p11 = result.filter(pl.col("id") == 11)
        # heart_rate has two leading nulls for patient 11
        hr = p11["heart_rate"].to_list()
        self.assertIsNotNone(hr[0], "Leading null should be filled (bfill)")
        self.assertIsNotNone(hr[1], "Leading null should be filled (bfill)")

    def test_trailing_nulls_filled(self):
        result = linear_fill(self.df)
        p12 = result.filter(pl.col("id") == 12)
        # temperature has trailing null for patient 12
        temp = p12["temperature"].to_list()
        self.assertIsNotNone(temp[-1], "Trailing null should be filled (ffill)")

    def test_categorical_forward_filled(self):
        result = linear_fill(self.df)
        p11 = result.filter(pl.col("id") == 11)
        avpu = p11["avpu"].to_list()
        # avpu[3] was None, should be carried forward from "pain"
        self.assertEqual(avpu[3], "pain")

    def test_no_cross_patient_leakage(self):
        # patient 12 starts at clock=0 with heart_rate=130; patient 11 ends at 120
        result = linear_fill(self.df)
        p12 = result.filter(pl.col("id") == 12)
        hr_p12 = p12["heart_rate"].to_list()
        self.assertNotEqual(hr_p12[0], 120.0, "Patient 12 should not inherit patient 11's last value")

    def test_numeric_values_correct(self):
        result = linear_fill(self.df)
        p11 = result.filter(pl.col("id") == 11)
        # respiratory_rate [None, 4, None, 5]: interior null at t=2 interpolates to 4.5
        rr = p11["respiratory_rate"].to_list()
        self.assertAlmostEqual(rr[2], 4.5, places=5)


class TestMiceFill(unittest.TestCase):
    def setUp(self):
        self.df = _make_df()

    def test_numeric_nulls_filled(self):
        result = mice_fill(self.df)
        num_nulls = result.select(
            pl.col("heart_rate", "respiratory_rate", "temperature", "systolic_bp")
        ).null_count().row(0)
        self.assertEqual(sum(num_nulls), 0, "All numeric nulls should be filled")

    def test_categorical_forward_filled(self):
        result = mice_fill(self.df)
        p11 = result.filter(pl.col("id") == 11)
        avpu = p11["avpu"].to_list()
        self.assertEqual(avpu[3], "pain")

    def test_no_cross_patient_leakage(self):
        # Run mice on a pair of patients where one has a known constant value.
        # Patient 13 has heart_rate all = 100; patient 14 has heart_rate all = 200 except one null.
        df = pl.DataFrame(
            {
                "id":         [13, 13, 13, 14, 14, 14],
                "clock":      [0,  1,  2,  0,  1,  2],
                "heart_rate": [100.0, 100.0, 100.0, 200.0, None, 200.0],
            }
        )
        result = mice_fill(df)
        p14 = result.filter(pl.col("id") == 14)
        hr = p14["heart_rate"].to_list()
        # The filled value must be near 200, not near 100
        self.assertGreater(hr[1], 150.0, "MICE should not pull from patient 13's distribution")

    def test_single_row_group_unchanged(self):
        df = pl.DataFrame(
            {
                "id":         [99],
                "clock":      [0],
                "heart_rate": [None],
            }
        )
        result = mice_fill(df)
        # single-row group can't be imputed; null must remain
        self.assertIsNone(result["heart_rate"][0])

    def test_all_null_numeric_column_per_group(self):
        """Columns with no observed values in a group must not crash MICE."""
        df = pl.DataFrame(
            {
                "id":                [1, 1, 1, 2, 2, 2],
                "clock":             [0, 1, 2, 0, 1, 2],
                "heart_rate":        [80.0, None, 85.0, None, None, None],
                "respiratory_rate":  [16.0, 16.0, 16.0, 18.0, None, 20.0],
                "temperature":       [37.0, 37.0, 37.0, None, None, None],
                "systolic_bp":       [120.0, 120.0, 120.0, 110.0, 110.0, 110.0],
                "oxygen_saturation": [98.0, 98.0, 98.0, 97.0, 97.0, 97.0],
            }
        )
        result = mice_fill(df)
        self.assertIsInstance(result, pl.DataFrame)
        # patient 2: heart_rate and temperature are all null — remain null
        p2 = result.filter(pl.col("id") == 2)
        self.assertEqual(p2["heart_rate"].null_count(), 3)
        self.assertEqual(p2["temperature"].null_count(), 3)
        # other imputable columns for patient 2 should be filled
        self.assertEqual(p2["respiratory_rate"].null_count(), 0)

    def test_returns_polars_dataframe(self):
        result = mice_fill(self.df)
        self.assertIsInstance(result, pl.DataFrame)


class TestKnnFill(unittest.TestCase):
    def setUp(self):
        self.df = _make_df()

    def test_numeric_nulls_filled(self):
        result = knn_fill(self.df)
        num_nulls = result.select(
            pl.col("heart_rate", "respiratory_rate", "temperature", "systolic_bp")
        ).null_count().row(0)
        self.assertEqual(sum(num_nulls), 0, "All numeric nulls should be filled")

    def test_categorical_forward_filled(self):
        result = knn_fill(self.df)
        p11 = result.filter(pl.col("id") == 11)
        avpu = p11["avpu"].to_list()
        self.assertEqual(avpu[3], "pain")

    def test_no_cross_patient_leakage(self):
        df = pl.DataFrame(
            {
                "id":         [13, 13, 13, 14, 14, 14],
                "clock":      [0,  1,  2,  0,  1,  2],
                "heart_rate": [100.0, 100.0, 100.0, 200.0, None, 200.0],
            }
        )
        result = knn_fill(df)
        p14 = result.filter(pl.col("id") == 14)
        hr = p14["heart_rate"].to_list()
        self.assertGreater(hr[1], 150.0, "KNN should not pull from patient 13's distribution")

    def test_n_neighbors_capped_for_small_groups(self):
        # Two rows — effective k must be 1, should not raise
        df = pl.DataFrame(
            {
                "id":         [1, 1],
                "clock":      [0, 1],
                "heart_rate": [None, 90.0],
            }
        )
        result = knn_fill(df)
        self.assertIsNotNone(result["heart_rate"][0])

    def test_single_row_group_unchanged(self):
        df = pl.DataFrame(
            {
                "id":         [99],
                "clock":      [0],
                "heart_rate": [None],
            }
        )
        result = knn_fill(df)
        self.assertIsNone(result["heart_rate"][0])

    def test_all_null_numeric_column_per_group(self):
        """Columns with no observed values in a group must not crash KNN."""
        df = pl.DataFrame(
            {
                "id":                [1, 1, 1, 2, 2, 2],
                "clock":             [0, 1, 2, 0, 1, 2],
                "heart_rate":        [80.0, None, 85.0, None, None, None],
                "respiratory_rate":  [16.0, 16.0, 16.0, 18.0, None, 20.0],
                "temperature":       [37.0, 37.0, 37.0, None, None, None],
                "systolic_bp":       [120.0, 120.0, 120.0, 110.0, 110.0, 110.0],
                "oxygen_saturation": [98.0, 98.0, 98.0, 97.0, 97.0, 97.0],
            }
        )
        result = knn_fill(df)
        self.assertIsInstance(result, pl.DataFrame)
        p2 = result.filter(pl.col("id") == 2)
        self.assertEqual(p2["heart_rate"].null_count(), 3)
        self.assertEqual(p2["temperature"].null_count(), 3)
        self.assertEqual(p2["respiratory_rate"].null_count(), 0)

    def test_returns_polars_dataframe(self):
        result = knn_fill(self.df)
        self.assertIsInstance(result, pl.DataFrame)


class TestImputeDispatcher(unittest.TestCase):
    def setUp(self):
        self.df = _make_df()

    def test_forward_strategy(self):
        result = impute(self.df, "forward")
        self.assertIsInstance(result, pl.DataFrame)

    def test_mean_strategy(self):
        result = impute(self.df, "mean")
        self.assertIsInstance(result, pl.DataFrame)

    def test_linear_strategy(self):
        result = impute(self.df, "linear")
        self.assertIsInstance(result, pl.DataFrame)

    def test_mice_strategy(self):
        result = impute(self.df, "mice")
        self.assertIsInstance(result, pl.DataFrame)

    def test_knn_strategy(self):
        result = impute(self.df, "knn")
        self.assertIsInstance(result, pl.DataFrame)

    def test_unknown_strategy_raises(self):
        with self.assertRaises(ValueError) as ctx:
            impute(self.df, "bogus")
        self.assertIn("bogus", str(ctx.exception))
        self.assertIn("forward", str(ctx.exception))

    def test_error_message_lists_valid_strategies(self):
        with self.assertRaises(ValueError) as ctx:
            impute(self.df, "saits")
        msg = str(ctx.exception)
        for s in ("forward", "mean", "linear", "mice", "knn"):
            self.assertIn(s, msg)


class TestIntegration(unittest.TestCase):
    """Smoke-test that new strategies work end-to-end via score()."""

    @staticmethod
    def _smoke_df() -> pl.DataFrame:
        return pl.DataFrame(
            {
                "CSN": [11, 11, 12],
                "clock": [0, 1, 2],
                "hr": [115, None, 120],
                "respiratory_rate": [None, 4, 5],
                "temperature": [37.5, None, 38.0],
                "systolic_bp": [None, 90, 80],
                "oxygen_saturation": [None, 95, 92],
                "avpu": [None, "alert", "pain"],
            }
        )

    def test_score_with_all_imputation_strategies(self):
        from earlywarn.scoring.batch_score import score

        df = self._smoke_df()
        score_kwargs = dict(
            id_col="CSN",
            clock_col="clock",
            ruleset_name="MEWS",
            aliases={"heart_rate": "hr"},
            suppress_warnings=True,
        )
        for strategy in ("forward", "mean", "linear", "mice", "knn"):
            with self.subTest(strategy=strategy):
                result = score(df, imputation_strategy=strategy, **score_kwargs)
                self.assertEqual(result.height, 3)
                self.assertGreater(
                    result["hr"].drop_nulls().len(),
                    0,
                    f"{strategy}: heart_rate scores are all null",
                )

    def test_score_with_linear_imputation(self):
        from earlywarn.scoring.batch_score import score

        df = pl.DataFrame(
            {
                "id":                [1,    1,    1   ],
                "clock":             [0,    1,    2   ],
                "heart_rate":        [80.0, None, 85.0],
                "respiratory_rate":  [16.0, 16.0, 16.0],
                "temperature":       [37.0, 37.0, 37.0],
                "systolic_bp":       [120.0,120.0,120.0],
                "oxygen_saturation": [98.0, 98.0, 98.0],
                "avpu":              ["alert","alert","alert"],
            }
        )
        result = score(df, ruleset_name="NEWS", imputation_strategy="linear", suppress_warnings=True)
        self.assertEqual(result.height, 3)
        self.assertTrue(any("total_score" in c for c in result.columns))

    def test_score_with_mice_imputation(self):
        from earlywarn.scoring.batch_score import score

        df = pl.DataFrame(
            {
                "id":                [1,    1,    1   ],
                "clock":             [0,    1,    2   ],
                "heart_rate":        [80.0, None, 85.0],
                "respiratory_rate":  [16.0, 16.0, 16.0],
                "temperature":       [37.0, 37.0, 37.0],
                "systolic_bp":       [120.0,120.0,120.0],
                "oxygen_saturation": [98.0, 98.0, 98.0],
                "avpu":              ["alert","alert","alert"],
            }
        )
        result = score(df, ruleset_name="NEWS", imputation_strategy="mice", suppress_warnings=True)
        self.assertEqual(result.height, 3)

    def test_score_with_knn_imputation(self):
        from earlywarn.scoring.batch_score import score

        df = pl.DataFrame(
            {
                "id":                [1,    1,    1   ],
                "clock":             [0,    1,    2   ],
                "heart_rate":        [80.0, None, 85.0],
                "respiratory_rate":  [16.0, 16.0, 16.0],
                "temperature":       [37.0, 37.0, 37.0],
                "systolic_bp":       [120.0,120.0,120.0],
                "oxygen_saturation": [98.0, 98.0, 98.0],
                "avpu":              ["alert","alert","alert"],
            }
        )
        result = score(df, ruleset_name="NEWS", imputation_strategy="knn", suppress_warnings=True)
        self.assertEqual(result.height, 3)


if __name__ == "__main__":
    unittest.main()


_ALL_STRATEGIES = (
    "forward",
    "mean",
    "linear",
    "mice",
    "knn",
    "running-mean",
    "linear-extrapolate",
)


class TestImputationDtype(unittest.TestCase):
    """Imputed values keep the integer dtype of their column."""

    @staticmethod
    def _df() -> pl.DataFrame:
        return pl.DataFrame(
            {
                "id": [1, 1, 1, 1],
                "clock": [0, 1, 2, 3],
                "heart_rate": [80, None, 85, None],
                "temperature": [37.0, None, 38.33, None],
            }
        )

    def test_mean_keeps_integer_dtype(self):
        result = mean_fill(self._df())
        self.assertEqual(result.schema["heart_rate"], pl.Int64)
        self.assertEqual(result["heart_rate"].null_count(), 0)

    def test_all_strategies_keep_integer_dtype(self):
        for strategy in _ALL_STRATEGIES:
            with self.subTest(strategy=strategy):
                result = impute(self._df(), strategy)
                self.assertEqual(result.schema["heart_rate"], pl.Int64)
