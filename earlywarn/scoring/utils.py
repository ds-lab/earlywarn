import polars as pl
from typing import Union


def _rename_back_aliases(
    data: Union[dict, pl.DataFrame], aliases: dict
) -> pl.DataFrame:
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
        return data
    if isinstance(data, pl.DataFrame):
        return _rename_back_aliases_df(data, aliases)
    elif isinstance(data, dict):
        return _rename_back_aliases_dict(data, aliases)
    else:
        raise TypeError("Input data must be a dictionary or a polars DataFrame.")


def _rename_back_aliases_dict(data: dict, aliases: dict) -> dict:
    """
    Rename keys in the dictionary back to their original names based on the provided aliases.
    Args:
        data (dict): The dictionary with keys to be renamed.
        aliases (dict): A dictionary mapping original keys to their aliases.
                        {'your_col_name':'expected_col_name'}
    Returns:
        dict: The dictionary with keys renamed back to their original names.
    """
    renamed_data = {}
    for k, v in data.items():
        if k in aliases:
            renamed_data[aliases[k]] = data.get(k, None)
        else:
            renamed_data[k] = v
    return renamed_data


def _rename_back_aliases_df(df: pl.DataFrame, aliases: dict) -> pl.DataFrame:
    """Rename columns in the DataFrame back to their original names based on the provided aliases.

    Parameters:
        df (pl.DataFrame): The DataFrame with columns to be renamed.
        aliases (dict): A dictionary mapping original column names to their aliases.
                        {'your_col_name':'expected_col_name'}

    Returns:
        pl.DataFrame: The DataFrame with columns renamed back to their original names.
    """
    for alias, original in aliases.items():
        if alias in df.columns:
            df = df.rename({alias: original})
    return df
