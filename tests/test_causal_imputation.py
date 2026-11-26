"""Tests for the causal imputation strategies ("running-mean", "linear-extrapolate").

Causal means: the imputed value at time t depends only on rows of the same id
with clock <= t, so imputing then truncating equals truncating then imputing.
"""

from datetime import datetime, timedelta

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from earlywarn.preprocessing.imputation import (
    impute,
    linear_extrapolate_fill,
    running_mean_fill,
)

CAUSAL = ("forward", "running-mean", "linear-extrapolate")
NEW = ("running-mean", "linear-extrapolate")
LOOK_AHEAD = ("mean", "linear")
CLOCKS = ("numeric", "datetime")


def causal_fixture(clock: str = "numeric") -> pl.DataFrame:
    """Three patients, irregular clocks, leading/middle/trailing gaps.

    Rows are deliberately not sorted by (id, clock). ``spo2`` is an integer
    column, ``avpu`` a string column; patient 2 has an all-null ``rr``.
    """
    rows = [
        # id, clock, hr,    spo2, rr,   avpu
        (2, 0,  100.0, 99,   None, "A"),
        (1, 0,  None,  None, 12.0, None),
        (1, 1,  80.0,  None, None, "A"),
        (3, 1,  None,  None, 20.0, None),
        (1, 3,  None,  95,   None, None),
        (2, 2,  None,  None, None, None),
        (1, 4,  90.0,  None, 18.0, "V"),
        (3, 2,  None,  90,   None, "A"),
        (3, 4,  60.0,  None, 22.0, None),
        (2, 5,  110.0, None, None, None),
        (1, 8,  None,  97,   None, None),
        (2, 6,  None,  92,   None, "P"),
        (3, 7,  None,  94,   None, "V"),
        (1, 9,  None,  None, 20.0, None),
        (3, 11, 70.0,  None, None, None),
        (3, 12, None,  None, None, None),
    ]
    df = pl.DataFrame(
        rows,
        schema={
            "id": pl.Int64,
            "clock": pl.Int64,
            "hr": pl.Float64,
            "spo2": pl.Int64,
            "rr": pl.Float64,
            "avpu": pl.String,
        },
        orient="row",
    )
    if clock == "datetime":
        base = datetime(2024, 1, 1, 8, 0)
        df = df.with_columns(
            pl.col("clock").map_elements(
                lambda m: base + timedelta(minutes=17 * m), return_dtype=pl.Datetime("us")
            )
        )
    elif clock != "numeric":
        raise ValueError(clock)
    return df


def main_example_fixture() -> pl.DataFrame:
    """The frame from ``earlywarn/preprocessing/imputation.py``'s ``__main__``."""
    return pl.DataFrame(
        {
            "id": [11, 11, 11, 11, 12, 12],
            "clock": [0, 1, 2, 3, 0, 1],
            "hr": [None, None, 115, 120, 130, None],
            "respiratory_rate": [None, 4, None, 5, None, 6],
            "temperature": [37.5, 38.0, None, 37.8, 36.5, 37.0],
            "systolic_bp": [90, 85, None, 80, 120, None],
            "oxygen_saturation": [95, None, 97, 96, 98, None],
            "avpu": [None, "alert", "pain", None, "alert", "pain"],
        }
    )


def _series(clock, values, dtype=pl.Float64):
    return pl.DataFrame(
        {"id": [1] * len(values), "clock": clock, "x": values},
        schema={"id": pl.Int64, "clock": pl.Int64, "x": dtype},
    )


def _sorted(df):
    return df.sort(["id", "clock"], maintain_order=True)


def _truncation_mismatches(df, strategy):
    """Cutoffs at which impute-then-truncate differs from truncate-then-impute."""
    full = _sorted(impute(df, strategy))
    bad = []
    for c in df["clock"].unique().sort():
        expected = full.filter(pl.col("clock") <= c)
        actual = _sorted(impute(df.filter(pl.col("clock") <= c), strategy))
        try:
            assert_frame_equal(actual, expected, check_exact=True)
        except AssertionError:
            bad.append(c)
    return bad


# --- 1. causality property --------------------------------------------------

@pytest.mark.parametrize("clock", CLOCKS)
@pytest.mark.parametrize("strategy", CAUSAL)
def test_causal_strategies_are_truncation_invariant(strategy, clock):
    assert _truncation_mismatches(causal_fixture(clock), strategy) == []


@pytest.mark.parametrize("clock", CLOCKS)
@pytest.mark.parametrize("strategy", LOOK_AHEAD)
def test_look_ahead_strategies_are_detected(strategy, clock):
    assert _truncation_mismatches(causal_fixture(clock), strategy) != []


# --- 2. hand-computed values ------------------------------------------------

def test_running_mean_values():
    out = running_mean_fill(_series([0, 1, 2, 3], [10, None, 20, None]))
    assert out["x"].to_list() == [10, 10, 20, 15]


def test_linear_extrapolate_unclamped():
    out = linear_extrapolate_fill(_series([0, 1, 2, 4], [10, 12, None, None]), clamp=False)
    assert out["x"].to_list() == [10, 12, 14, 18]


def test_linear_extrapolate_clamped_to_observed_max():
    df = _series([0, 1, 2, 4], [10, 12, None, None])
    assert linear_extrapolate_fill(df)["x"].to_list() == [10, 12, 12, 12]
    # impute() uses the default, clamp=True
    assert impute(df, "linear-extrapolate")["x"].to_list() == [10, 12, 12, 12]


def test_linear_extrapolate_clamped_to_observed_min():
    out = linear_extrapolate_fill(_series([0, 1, 5], [8, 4, None]))
    assert out["x"].to_list() == [8, 4, 4]


def test_linear_extrapolate_irregular_clock():
    out = linear_extrapolate_fill(_series([0, 2, 3], [10, 14, None]), clamp=False)
    assert out["x"].to_list() == [10, 14, 16]


def test_linear_extrapolate_datetime_clock_is_time_weighted():
    df = _series([0, 2, 3], [10, 14, None]).with_columns(
        pl.from_epoch(pl.col("clock") * 3600, time_unit="s").cast(pl.Datetime("ns"))
    )
    out = linear_extrapolate_fill(df, clamp=False)
    assert out["x"].to_list() == [10, 14, 16]


def test_linear_extrapolate_single_observation_carried_forward():
    out = linear_extrapolate_fill(_series([0, 1, 2, 3], [None, 5, None, None]), clamp=False)
    assert out["x"].to_list() == [None, 5, 5, 5]


def test_duplicate_clocks_see_each_other():
    # The null at clock 1 sees the observation at the same clock (clock <= t).
    df = _series([0, 1, 1, 2], [10, None, 12, None])
    assert running_mean_fill(df)["x"].to_list() == [10, 11, 12, 11]
    assert linear_extrapolate_fill(df, clamp=False)["x"].to_list() == [10, 12, 12, 14]


# --- 3. leading nulls, observed values, no leakage --------------------------

@pytest.mark.parametrize("clock", CLOCKS)
@pytest.mark.parametrize("strategy", NEW)
def test_leading_nulls_stay_null_and_observed_untouched(strategy, clock):
    df = _sorted(causal_fixture(clock))
    out = impute(df, strategy)
    for c in ("hr", "spo2", "rr", "avpu"):
        check = df.select(
            seen=pl.col(c).is_not_null().cum_sum().over("id"), x=pl.col(c)
        ).with_columns(y=out[c])
        # before the first observation: still null
        assert check.filter(pl.col("seen") == 0)["y"].null_count() == (check["seen"] == 0).sum()
        # after the first observation: filled
        assert check.filter(pl.col("seen") > 0)["y"].null_count() == 0
        # observed values unchanged
        observed = check.filter(pl.col("x").is_not_null())
        assert observed["x"].to_list() == observed["y"].to_list()


@pytest.mark.parametrize("clock", CLOCKS)
@pytest.mark.parametrize("strategy", NEW)
def test_no_cross_patient_leakage(strategy, clock):
    df = causal_fixture(clock)
    full = impute(df, strategy)
    for pid in df["id"].unique():
        alone = impute(df.filter(pl.col("id") == pid), strategy)
        assert_frame_equal(alone, full.filter(pl.col("id") == pid), check_exact=True)


def test_all_null_column_stays_null():
    out = impute(causal_fixture(), "linear-extrapolate")
    assert out.filter(pl.col("id") == 2)["rr"].null_count() == 4


# --- 4. dtypes ----------------------------------------------------------------

@pytest.mark.parametrize("clock", CLOCKS)
@pytest.mark.parametrize("strategy", NEW)
def test_dtypes_preserved_and_strings_forward_filled(strategy, clock):
    df = causal_fixture(clock)
    out = impute(df, strategy)
    assert out.schema == df.schema
    assert out["avpu"].to_list() == impute(df, "forward")["avpu"].to_list()


@pytest.mark.parametrize("strategy", NEW)
def test_integer_fill_is_rounded(strategy):
    # running-mean: (1 + 2) / 2 = 1.5 -> rounded to 2
    # linear-extrapolate: 3, clamped to the observed max 2
    df = _series([0, 1, 2], [1, 2, None], dtype=pl.Int32)
    out = impute(df, strategy)
    assert out.schema["x"] == pl.Int32
    assert out["x"].to_list() == [1, 2, 2]


def test_main_example_integer_columns():
    df = main_example_fixture()
    for strategy in NEW:
        assert impute(df, strategy).schema == df.schema


# --- 5. hand-computed values of the whole-trajectory strategies -------------

@pytest.mark.parametrize(
    "strategy, expected",
    [
        ("forward", [None, 10, 10, 20, 20]),
        ("mean", [15, 10, 15, 20, 15]),
        ("linear", [10, 10, 15, 20, 20]),
    ],
)
@pytest.mark.parametrize("dtype", (pl.Float64, pl.Int64))
def test_existing_strategy_values(strategy, expected, dtype):
    out = impute(_series([0, 1, 2, 3, 4], [None, 10, None, 20, None], dtype), strategy)
    assert out.schema["x"] == dtype
    assert out["x"].to_list() == expected


# --- dispatcher ----------------------------------------------------------------

def test_unknown_strategy_lists_new_choices():
    with pytest.raises(ValueError) as exc:
        impute(causal_fixture(), "causal-mice")
    for s in ("forward", "mean", "linear", "mice", "knn", *NEW):
        assert f"'{s}'" in str(exc.value)


# --- 6. end to end ----------------------------------------------------------

@pytest.mark.parametrize("strategy", NEW)
def test_score_news_end_to_end(strategy):
    from earlywarn.scoring.batch_score import score

    df = main_example_fixture()
    result = score(
        df,
        ruleset_name="NEWS",
        imputation_strategy=strategy,
        aliases={"heart_rate": "hr"},
        suppress_warnings=True,
    )
    assert result.height == df.height
    assert result["NEWS_total_score"].null_count() == 0
    # hr is scored in place; patient 11's two leading nulls stay unscored
    assert result["hr"].null_count() == 2
