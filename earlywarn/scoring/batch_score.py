import math
from pathlib import Path
import pandas as pd
import polars as pl
import numpy as np
from typing import Union

from earlywarn.preprocessing.validation import validate_input_data
from earlywarn.preprocessing.imputation import impute
from earlywarn.rulesets.config_loader import _load_ruleset_config, get_range_decimals
from earlywarn.scoring.utils import _rename_back_aliases

# Absorbs float representation error in half-up rounding (38.05 * 10 is
# 380.49999999999994); far below any clinically meaningful precision.
_HALF_UP_EPS = 1e-9


def _round_to_range_precision(value, decimals):
    """
    Round *value* half-up to *decimals* places, the precision of the ruleset ranges.

    Ranges leave gaps at their own precision (e.g. [36.1, 38.0], [38.1, 39.0]),
    so a value with more decimals (38.05) would match no range. The small
    epsilon makes 38.05 round to 38.1 although the float 38.05 is 38.04999...
    """
    if decimals is None or isinstance(value, (bool, np.bool_, int, np.integer)):
        return value
    scale = 10.0**decimals
    return math.floor(value * scale + 0.5 + _HALF_UP_EPS) / scale


def _round_array_to_range_precision(arr: np.ndarray, decimals) -> np.ndarray:
    """Vectorized ``_round_to_range_precision`` for a column; NaN stays NaN."""
    if decimals is None or arr.dtype.kind != "f":
        return arr
    scale = 10.0**decimals
    return np.floor(arr * scale + 0.5 + _HALF_UP_EPS) / scale


def _get_parameter_score(
    value: Union[int, str], ruleset_col_def: dict, round_value: bool = True
) -> int:
    """
    Score *value* against a parameter's ranges.

    Numeric values are first rounded to the precision of the ranges (see
    ``get_range_decimals``), so values with more decimals than the ruleset
    still get a score. Batch callers round a whole column at once and pass
    ``round_value=False``.
    """
    if pd.isna(value):  # Check for NaN values using pandas
        return np.nan

    if isinstance(value, (int, float, bool, np.integer, np.floating, np.bool_)):
        if round_value:
            value = _round_to_range_precision(
                value, get_range_decimals(ruleset_col_def)
            )
        for range_entry in ruleset_col_def["ranges"]:
            if range_entry["range"][0] <= value <= range_entry["range"][1]:
                return range_entry["score"]
    elif isinstance(value, str):
        normalized = value.strip().lower()
        for range_entry in ruleset_col_def["ranges"]:
            canonical = range_entry["range"].lower()
            # single letter matches the AVPU shorthand, e.g. "U" -> "unresponsive"
            if canonical == normalized or (
                len(normalized) == 1 and canonical.startswith(normalized)
            ):
                return range_entry["score"]

    return np.nan


def _get_zero_range_bounds(ruleset_col_def: dict) -> tuple:
    numeric_zero_ranges = [
        r["range"]
        for r in ruleset_col_def["ranges"]
        if r["score"] == 0 and isinstance(r["range"], (list, tuple))
    ]

    if not numeric_zero_ranges:
        return None, None

    z_mins = [r[0] for r in numeric_zero_ranges]
    z_maxs = [r[1] for r in numeric_zero_ranges]

    return min(z_mins), max(z_maxs)


def _get_parameter_direction(
    value: Union[int, str], ruleset_col_def: dict, z_min, z_max, round_value: bool = True
) -> Union[str, None]:
    if pd.isna(value):
        return None

    if round_value and isinstance(value, (float, np.floating)):
        value = _round_to_range_precision(value, get_range_decimals(ruleset_col_def))

    score = _get_parameter_score(value, ruleset_col_def, round_value=False)
    if score == 0:
        return "normal"

    if isinstance(value, (int, float, np.integer, np.floating)) and z_min is not None and z_max is not None:
        if value > z_max:
            return "high"
        elif value < z_min:
            return "low"

    return None


def _direction_batch(arr: np.ndarray, ruleset_col_def: dict) -> pl.Series:
    z_min, z_max = _get_zero_range_bounds(ruleset_col_def)
    arr = _round_array_to_range_precision(arr, get_range_decimals(ruleset_col_def))
    result = [
        _get_parameter_direction(v, ruleset_col_def, z_min, z_max, round_value=False)
        for v in arr
    ]
    return pl.Series(result, dtype=pl.Utf8)


def _score_batch(arr: np.ndarray, ruleset_col_def: dict) -> pl.Series:
    arr = _round_array_to_range_precision(arr, get_range_decimals(ruleset_col_def))
    result = [_get_parameter_score(v, ruleset_col_def, round_value=False) for v in arr]
    return pl.Series(result, dtype=pl.Float64)


def _sum_with_nan(row):
    arr = row.to_numpy()
    s = np.nansum(arr, axis=1)
    all_nan = np.all(np.isnan(arr), axis=1)
    s[all_nan] = np.nan
    return pl.Series(values=s, dtype=pl.Float64)


def _normalize_row(scores: dict, ruleset_col_defs: dict) -> float:
    max_possible = 0
    total_score = 0
    for key, value in scores.items():
        if "total_score" in key:
            total_score = value
            continue
        if value is None or np.isnan(value):
            continue
        match = next((k for k in ruleset_col_defs.keys() if key == k), None)
        max_possible += ruleset_col_defs.get(match, None).get("max_score", None)
    return total_score / max_possible if max_possible > 0 else np.nan


def _normalize_batch(arr: np.ndarray, ruleset_col_defs: dict) -> float:
    return np.array([_normalize_row(v, ruleset_col_defs) for v in arr])


def score(
    df: Union[pl.DataFrame, pd.DataFrame],
    id_col: str = "id",
    clock_col: str = "clock",
    ruleset_name: str = None,
    custom_ruleset_path: Union[str, Path] = None,
    aliases: dict = None,
    imputation_strategy: str = None,
    score_gap_strategy: str = None,
    normalize: bool = False,
    strict: bool = False,
    suppress_warnings: bool = False,
    add_directionality: bool = False,
    keep_only_scored_columns: bool = False
) -> Union[pl.DataFrame, pd.DataFrame]:
    """
    Compute and aggregate early warning scores for each column in the input DataFrame based on a ruleset.
    The function supports both Polars and pandas DataFrames, returning a DataFrame of the same
    type as the input.
    Parameters:
        df (Union[pl.DataFrame, pd.DataFrame]): The input DataFrame containing data to be scored.
        id_col (str, optional): The name of the column representing patient IDs. Defaults to "id".
        clock_col (str, optional): The name of the column representing time or clock values.
                                  Defaults to "clock".
        ruleset_name (str): The name of the scoring ruleset to be used.
                                      Built-in: NEWS, MEWS, qSOFA, ViEWS, CEWS, SEWS, Worthing PSS, RAPS, GMNEWS.
        custom_ruleset_path (Union[str, Path], optional): Path to a custom ruleset configuration file. Defaults to None.
        aliases (dict, optional): A dictionary mapping column names in the DataFrame to their corresponding names in the ruleset. {'expected_col_name':'your_col_name'}.
                                  This is useful for handling discrepancies between DataFrame column names and ruleset definitions.
                                  Expected column names can be accessed via e.g. 'earlywarn.rulesets.NEWS.get_parameters()', 'earlywarn.rulesets.NEWS.get_alias_template()' can be used to generate a template.
        imputation_strategy (str, optional): The strategy to use for imputing missing values in the DataFrame.
                                      Supported strategies: 'forward', 'running-mean', 'linear-extrapolate',
                                      'mean', 'linear', 'mice', 'knn'. All strategies operate per patient id.
                                      Causal (a value at time t uses only data at clock <= t): 'forward',
                                      'running-mean', 'linear-extrapolate'. Whole-trajectory (use values
                                      observed after t): 'mean', 'linear', 'mice', 'knn'.
                                      'mice' and 'knn' require scikit-learn. See
                                      earlywarn.preprocessing.imputation.impute for details. Defaults to None.
        score_gap_strategy (str, optional): The strategy to use for handling gaps after scoring (missing summands). Not necessary if imputation_strategy is set. Supported strategies: 'assume-normal' (0), 'assume-worst' (max scorable score), 'assume-row-worst'(highest score per row).
        normalize (bool, optional): If set to True, normalizes the total score by the maximum possible score for the ruleset.
                                    Defaults to False.
        strict (bool, optional): If set to True, performs strict validation of the input data against the ruleset.
                            Defaults to False.
        suppress_warnings (bool, optional): If set to True, suppresses warnings during validation and scoring. Defaults to False.
        add_directionality (bool, optional): If set to True, adds columns indicating whether the value was "normal", "high", or "low". Most EWS score in both directions, so this can be useful for interpretation.
                                             Defaults to False.
        keep_only_scored_columns (bool, optional): If set to True, only keeps the scored columns in the returned DataFrame.
                                                   Defaults to False.
    Returns:
        Union[pl.DataFrame, pd.DataFrame]: A DataFrame containing the computed scores for each column in the input DataFrame.
                                           The DataFrame will include the original 'id' and 'clock' columns, along with the scores
                                           for each parameter and a total score for the ruleset.
    Raises:
        Exception: May raise an error if there is a problem loading the ruleset configuration, validating the input data,
                   or computing the scores.
    """
    if ruleset_name is None:
        raise ValueError("Parameter ´ruleset_name´ must be provided, e.g.: 'NEWS'.")

    if id_col != "id":
        aliases = aliases or {}
        aliases = {**aliases, "id": id_col}
    if clock_col != "clock":
        aliases = aliases or {}
        aliases = {**aliases, "clock": clock_col}

    ruleset_definition = _load_ruleset_config(ruleset_name, custom_ruleset_path)
    validated_df = validate_input_data(
        df, ruleset_name, ruleset_definition, strict, aliases, suppress_warnings
    )

    if imputation_strategy is not None:
        validated_df = validated_df.sort(["id", "clock"])
        imputed_df = impute(validated_df, imputation_strategy)
    else:
        imputed_df = validated_df

    scored_df = imputed_df.clone()

    score_keys = []
    for col in imputed_df.columns:
        if col in ruleset_definition:
            ruleset_col_def = ruleset_definition[col]
            if add_directionality:
                scored_df = scored_df.with_columns(
                    pl.struct([col])
                    .map_batches(
                        lambda batch, c=col, r=ruleset_col_def: _direction_batch(
                            batch.struct.field(c).to_numpy(), r
                        ),
                        return_dtype=pl.Utf8,
                    )
                    .alias(f"{col}_dir")
                )

            scored_df = scored_df.with_columns(
                pl.struct([col])
                .map_batches(
                    lambda batch, c=col, r=ruleset_col_def: _score_batch(
                        batch.struct.field(c).to_numpy(), r
                    ),
                    return_dtype=pl.Float64,
                )
                .alias(f"{col}")
            )
            score_keys.append(f"{col}")

    if not score_keys:
        raise ValueError(
            f"No valid scoring columns found in the DataFrame for ruleset '{ruleset_name}'."
        )
        
    if score_gap_strategy is not None:
        if score_gap_strategy == "assume-normal":
            scored_df = scored_df.with_columns([
                pl.col(c).fill_nan(0) for c in score_keys
            ])
        elif score_gap_strategy == "assume-worst":
            exprs = []
            for c in score_keys:
                max_score = ruleset_definition[c].get("max_score", None)
                if max_score is not None:
                    exprs.append(pl.col(c).fill_nan(max_score))
                else:
                    raise ValueError(f"Missing 'max_score' for parameter '{c}' in ruleset '{ruleset_name}'. Cannot apply 'assume-worst' strategy.")
            if exprs:
                scored_df = scored_df.with_columns(exprs)
        elif score_gap_strategy == "assume-row-worst":
            # This strategy assumes the currently highest/worst score at this observed timestamp. E.g. (hr:0, sbp:2, gcs:None) -> (hr:0, sbp:2, gcs:2)
            row_max_expr = pl.max_horizontal([
                pl.col(k).fill_nan(None) for k in score_keys
            ])
            exprs = []
            for c in score_keys:
                max_score = ruleset_definition[c].get("max_score", None)
                
                if max_score is not None:
                    # take row max but cap it at the max_score for this parameter, e.g. if row_max=3 but max_score=2, then fill with 2
                    capped_fill_expr = (
                        pl.when(row_max_expr.is_not_null())
                        .then(pl.min_horizontal([row_max_expr, pl.lit(max_score)]))
                        .otherwise(pl.lit(float('nan')))
                    )
                    exprs.append(pl.col(c).fill_nan(capped_fill_expr))
                else:
                    raise ValueError(f"Missing 'max_score' for parameter '{c}' in ruleset '{ruleset_name}'. Cannot apply 'assume-row-worst' strategy.")
            scored_df = scored_df.with_columns(exprs)
        else:
            raise ValueError(
                f"Invalid score_gap_strategy '{score_gap_strategy}'. Supported strategies: 'assume-normal', 'assume-worst', 'assume-row-worst'."
            )

    scored_df = scored_df.with_columns(
        pl.struct(score_keys)
        .map_batches(_sum_with_nan, return_dtype=pl.Float64)
        .alias(ruleset_name + "_total_score")
    )

    # validation renamed the user's columns to canonical names, and
    # _rename_back_aliases only runs after this select, so select canonically.
    cols = []
    if "id" in scored_df.columns:
        cols.append(pl.col("id"))
    if "clock" in scored_df.columns:
        cols.append(pl.col("clock"))

    for col in score_keys:
        cols.append(pl.col(col))
        if add_directionality:
            cols.append(pl.col(f"{col}_dir"))

    cols.append(pl.col(ruleset_name + "_total_score"))

    if normalize:
        score_keys.append(f"{ruleset_name}_total_score")
        scored_df = scored_df.with_columns(
            pl.struct(score_keys)
            .map_batches(
                lambda batch: _normalize_batch(batch, ruleset_definition),
                return_dtype=pl.Float64,
            )
            .alias(ruleset_name + "_total_score_normalized")
        )
        cols.append(pl.col(ruleset_name + "_total_score_normalized"))
        
    if keep_only_scored_columns:
        scored_df = scored_df.select(cols)

    scored_df = _rename_back_aliases(scored_df, aliases)
    scored_df = scored_df.fill_nan(None)

    # Return as pandas DataFrame if input was pandas
    if isinstance(df, pd.DataFrame):
        return scored_df.to_pandas()
    else:
        return scored_df


if __name__ == "__main__":
    pl.Config.set_tbl_cols(25)
    # Example usage
    df = pl.DataFrame(
        {
            "CSN": [11, 11, 12, 12],
            "clock": [0, 1, 2, 2],
            "hr": [115, None, 120, None],
            "respiratory_rate": [None, 14, 15, None],
            "temperature": [37.5, None, 38.0, None],
            "systolic_bp": [None, 10, 80, None],
            "oxygen_saturation": [None, 95, 92, None],
            "inspired_o2": [0, 1, 1, None],
            "avpu": [None, "A", "pain", None],
            "test_extra": [1, 2, 3, 4],
            "gcs": [15, 14, 13, None],
        }
    )
    import earlywarn

    aliases = earlywarn.rulesets.NEWS.get_alias_template()
    scored_df = score(
        df,
        id_col="CSN",
        clock_col="clock",
        ruleset_name="MEWS",
        custom_ruleset_path=None,
        strict=False,
        normalize=True,
        aliases={"heart_rate": "hr"},
        suppress_warnings=False,
        #imputation_strategy="forward",
        score_gap_strategy="assume-worst",
        add_directionality=True,
        keep_only_scored_columns=True
    )
    print(scored_df)
    print(type(df))
