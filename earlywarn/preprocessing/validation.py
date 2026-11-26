# TODO: input validation
import pandas as pd
import polars as pl
from rich.console import Console
from rich.panel import Panel
from typing import Union

NUMERIC_FIELDS = {
    "heart_rate",
    "respiratory_rate",
    "systolic_bp",
    "mean_arterial_pressure",
    "temperature",
    "oxygen_saturation",
    "gcs",
    "inspired_o2",
}
STRING_FIELDS = {"avpu"}
BOOLEAN_FIELDS = {"inspired_o2"}

NUMERIC_DTYPES = {
    pl.Int8,
    pl.Int16,
    pl.Int32,
    pl.Int64,
    pl.UInt8,
    pl.UInt16,
    pl.UInt32,
    pl.UInt64,
    pl.Float32,
    pl.Float64,
}

SURPRESS_WARNINGS = False

console = Console()


def rich_warning(msg):
    panel = Panel(
        f"[bold yellow]⚠️ WARNING[/bold yellow]\n{msg}", border_style="yellow", title="!"
    )
    if not SURPRESS_WARNINGS:
        console.print(panel)


def _rename_aliases(df: pl.DataFrame, aliases: dict) -> pl.DataFrame:
    """
    Rename columns in the DataFrame back to their original names based on the provided aliases.
    Args:
        df (pl.DataFrame): The DataFrame with columns to be renamed.
        aliases (dict): A dictionary mapping original column names to their aliases.
                        {'your_col_name':'expected_col_name'}
    Returns:
        pl.DataFrame: The DataFrame with columns renamed back to their original names.
    """
    if aliases is None:
        return df
    for alias, original in aliases.items():
        if original in df.columns:
            df = df.rename({original: alias})
    return df


def _check_column_names(
    df: pl.DataFrame,
    ruleset_name: str,
    ruleset_definition: dict,
    strict: bool = False,
    aliases: dict = None,
) -> tuple:
    parameter_keys = set(ruleset_definition.keys()) - {"threshold", "max"}
    expected_columns_for_scoring = parameter_keys
    expected_columns_for_analysis = parameter_keys | {"id", "clock"}

    data_out = df.clone()
    data_out = _rename_aliases(data_out, aliases)

    missing = expected_columns_for_scoring - set(data_out.columns)
    missing_for_analysis = expected_columns_for_analysis - set(data_out.columns)
    extra = set(data_out.columns) - expected_columns_for_analysis

    if missing:
        msg = f"Missing input parameter for {ruleset_name}: {sorted(missing)}. If parameter names mismatch please specify 'aliases' accordingly. Total score will be calculated with missing parameters set to 0."
        if strict:
            raise ValueError(msg)
        else:
            rich_warning(msg)

    if missing_for_analysis:
        msg = f"Missing input parameter for analysis: {sorted(missing_for_analysis)}. Add field to DataFrame to use earlywarn.features functionalities. This has no consequences for scoring."
        rich_warning(msg)

    if extra:
        rich_warning(f"Unexpected fields present: {sorted(extra)}.")

    return data_out, expected_columns_for_analysis


def _check_column_types(df: pl.DataFrame, expected_columns: set, strict: bool = False):
    wrong_types = []

    for col in expected_columns:
        if col in df.columns:
            dtype = df.schema[col]

            if isinstance(dtype, pl.Null):
                continue

            # A field may belong to more than one set: inspired_o2 is scored from
            # 0/1 ranges, so both a boolean and a numeric column are valid input.
            allowed, labels = set(), []
            if col in NUMERIC_FIELDS:
                allowed |= NUMERIC_DTYPES
                labels.append("numeric")
            if col in BOOLEAN_FIELDS:
                allowed.add(pl.Boolean)
                labels.append("boolean")
            if col in STRING_FIELDS:
                allowed.add(pl.Utf8)
                labels.append("string")

            if allowed and dtype not in allowed:
                wrong_types.append((col, str(dtype), " or ".join(labels)))

    if wrong_types:
        msg = "Columns with invalid value types:\n" + "\n".join(
            f"  - {col}: expected {expected}, got {dtype}"
            for col, dtype, expected in wrong_types
        )
        raise TypeError(msg)


def validate_input_data(
    df: Union[pl.DataFrame, pd.DataFrame],
    ruleset_name: str,
    ruleset_definition: dict,
    strict: bool = False,
    aliases: dict = None,
    suppress_warnings: bool = False,
) -> pl.DataFrame:
    """
    Validate and process input data using the specified ruleset.

    Args:
        df (Union[pl.DataFrame, pd.DataFrame]): The input dataframe to be validated.
        ruleset_name (str): The name of the ruleset to use for validation.
        ruleset_definition (dict): A dictionary containing the ruleset definitions and required parameter names for validation.
        strict (bool, optional): If True, enforces strict validation rules. Defaults to False.
    Returns:
        pl.DataFrame: The validated and processed Polars DataFrame.
    Raises:
        TypeError: If the input dataframe is not a Pandas or Polars DataFrame.
    """
    global SUPPRESS_WARNINGS
    SUPPRESS_WARNINGS = suppress_warnings

    if isinstance(df, pd.DataFrame):
        df = pl.from_pandas(df)
    elif isinstance(df, dict):
        df = pl.DataFrame(df)
    elif not isinstance(df, pl.DataFrame):
        raise TypeError("Input must be a Pandas or Polars DataFrame.")

    checked_df, expected_columns = _check_column_names(
        df, ruleset_name, ruleset_definition, strict, aliases
    )

    _check_column_types(checked_df, expected_columns, strict)

    return checked_df
