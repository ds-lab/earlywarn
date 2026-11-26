import numpy as np
import polars as pl


def rolling_features(
    df: pl.DataFrame,
    id_col: str = "id",
    clock_col: str = "clock",
    cols: list = None,
    rolling_window_size: int = None,
    exponentially_weighted_mean_alpha: float = 0.3,
    risk_threshold: float = 0.5,
) -> pl.DataFrame:
    """
    Extract static features from the DataFrame.

    Args:
        df (pl.DataFrame): The input DataFrame containing patient data.
        id_col (str): The column name that identifies unique patients (default is "id"). Not necessary if all data belongs to a single patient.
        clock_col (str): The column name that contains the timestamp or clock information (default is "clock").
        cols (list, optional): List of columns to extract features from. If None, all columns except the id_col will be used.
        rolling_window_size (int, optional): The size of the rolling window to compute features. If None, the rolling window will include all rows from the start up to the current row.
        exponentially_weighted_mean_alpha (float, optional): The alpha parameter for exponentially weighted mean. If None, the rolling mean will be used.
        risk_threshold (float, optional): The threshold value to count measurements above it. Default is 0.5.

    Returns:
        pl.DataFrame: A DataFrame with static features extracted.
                        - The features include rolling mean,
                          rolling standard deviation, rolling variance,
                          rolling maximum, rolling minimum, rolling null count,
                          rolling null rate, exponentially weighted mean,
                          count of scores above the risk threshold,
                          time of last score below the risk threshold,
                          current trend (difference to mean of the rolling window),
                          coefficient of variation, count of mean crossings,
                          and duration since last below threshold.
    """
    if clock_col not in df.columns:
        raise ValueError(
            f"Column '{clock_col}' must be present in the DataFrame, as a order should be defined. Clock must either be a datetime or an integer column."
        )

    if not cols:
        cols = [c for c in df.columns if c != id_col and c != clock_col]

    if id_col not in df.columns:
        # Add id column if not present, useful if the DataFrame is not indexed by id and all rows belong to the same patient.
        was_an_id_col_present = False
        df = _generate_id_col(df, id_col)
    else:
        was_an_id_col_present = True

    df = df.sort([id_col, clock_col])
    # Add "clock_no" column if not present
    if "clock_no" not in df.columns:
        _generate_clock_no_col(df, id_col, clock_col)

    if rolling_window_size is None:
        rolling_window_size = df.height

    features_df = df.with_columns(
        [
            pl.col(c)
            .rolling_mean(window_size=rolling_window_size, min_samples=1)
            .over(id_col)
            .alias(f"rolling_mean_{c}")
            for c in cols
        ]
        + [
            pl.col(c)
            .rolling_std(window_size=rolling_window_size, min_samples=1)
            .over(id_col)
            .alias(f"rolling_std_{c}")
            for c in cols
        ]
        + [
            pl.col(c)
            .rolling_var(window_size=rolling_window_size, min_samples=1)
            .over(id_col)
            .alias(f"rolling_var_{c}")
            for c in cols
        ]
        + [
            pl.col(c)
            .rolling_max(window_size=rolling_window_size, min_samples=1)
            .over(id_col)
            .alias(f"rolling_max_{c}")
            for c in cols
        ]
        + [
            pl.col(c)
            .rolling_min(window_size=rolling_window_size, min_samples=1)
            .over(id_col)
            .alias(f"rolling_min_{c}")
            for c in cols
        ]
        + [
            pl.col(c)
            .is_null()
            .rolling_sum(window_size=rolling_window_size, min_samples=1)
            .over(id_col)
            .alias(f"rolling_null_count_{c}")
            for c in cols
        ]
        + [
            # Rolling null rate
            (
                pl.col(c)
                .is_null()
                .rolling_sum(window_size=rolling_window_size, min_samples=1)
                .over(id_col)
                / pl.col(id_col).cum_count().over(id_col)
            ).alias(f"rolling_null_rate_{c}")
            for c in cols
        ]
        + [
            # Exponentially weighted mean
            (
                pl.col(c).ewm_mean(alpha=exponentially_weighted_mean_alpha).over(id_col)
            ).alias(f"ewm_{c}")
            for c in cols
        ]
        + [
            # Count of scores above a threshold (e.g., 0)
            (pl.col(c) > risk_threshold)
            .rolling_sum(window_size=rolling_window_size, min_samples=1)
            .over(id_col)
            .alias(f"rolling_above_threshold_count_{c}")
            for c in cols
        ]
    )

    features_df = features_df.with_columns(
        [
            # Current trend (difference to mean of the rolling window)
            (pl.col(c) - pl.col(f"rolling_mean_{c}")).alias(f"current_diff_to_mean_{c}")
            for c in cols
        ]
        + [
            # Coefficient of variation
            (pl.col(f"rolling_std_{c}") / pl.col(f"rolling_mean_{c}").abs()).alias(
                f"rolling_cv_{c}"
            )
            for c in cols
        ]
        + [
            # Count of mean crossings
            (
                ((pl.col(c) - pl.col(f"rolling_mean_{c}")).sign().diff().abs() > 0)
                .rolling_sum(window_size=rolling_window_size, min_samples=1)
                .over(id_col)
            ).alias(f"rolling_mean_crossing_count_{c}")
            for c in cols
        ]
    )

    if not was_an_id_col_present:
        # If we added an id column, we can drop the original columns
        features_df = features_df.drop(id_col)

    return features_df


def rolling_area_under_the_curve(
    df: pl.DataFrame,
    id_col: str = "id",
    clock_col: str = "clock",
    cols: list = None,
    rolling_window_size: int = None,
):
    """
    Calculate the rolling area under the curve (AUC) for specified columns in a DataFrame.
    This function computes the AUC using the trapezoidal rule, considering the time intervals between measurements.
    It fills missing values using linear interpolation and calculates the cumulative AUC for each id.

    Parameters:
        df (pl.DataFrame): The input DataFrame containing case data.
        id_col (str): The column name that identifies unique cases (default is "id"). Not necessary if all data belongs to a single case.
        clock_col (str): The column name that contains the timestamp or clock information (default is "clock").
        cols (list, optional): List of columns to calculate AUC for. If None, all columns except the id_col and clock_col will be used.
    Returns:
        pl.DataFrame: A DataFrame with the rolling AUC for each specified column, indexed by ID and clock.
    """
    if clock_col not in df.columns:
        raise ValueError(
            f"Column '{clock_col}' must be present in the DataFrame, as a order should be defined. Clock must either be a datetime or an integer column."
        )

    if not cols:
        cols = [c for c in df.columns if c != id_col and c != clock_col]

    if id_col not in df.columns:
        # Add id column if not present, useful if the DataFrame is not indexed by id and all rows belong to the same patient.
        was_an_id_col_present = False
        df = _generate_id_col(df, id_col)
    else:
        was_an_id_col_present = True

    df = df.sort([id_col, clock_col])

    if rolling_window_size is None:
        rolling_window_size = df.height

    # Interpolate linearly to fill missing values
    df = df.with_columns(
        [pl.col(c).interpolate(method="linear").over(id_col).alias(c) for c in cols]
    )

    # Calculate Partial trapezoid areas (AUC)
    df = df.with_columns(
        (
            [
                (
                    (pl.col(c) + pl.col(c).shift(1))
                    / 2
                    * (
                        pl.col(clock_col).cast(pl.Int64)
                        - pl.col(clock_col).shift(1).cast(pl.Int64)
                    ).over(id_col)
                ).alias(f"partial_area_{c}")
                for c in cols
            ]  # for each column
        )
    )

    # first row gets null; replace with 0 for clean sums
    df = df.with_columns([pl.col(f"partial_area_{c}").fill_null(0) for c in cols])

    # Cumulative area (from t₀)
    df = df.with_columns(
        [
            pl.col(f"partial_area_{c}").cum_sum().over(id_col).alias(f"cum_auc_{c}")
            for c in cols
        ]
    )

    # Rolling AUC over a 1-hour time window
    df = df.with_columns(
        [
            pl.col(f"partial_area_{c}")
            .rolling_sum(window_size=rolling_window_size, min_samples=1)
            .over(id_col)
            .alias(f"rolling_auc_{c}")
            for c in cols
        ]
    )

    result_df = df.select(
        [id_col, clock_col] + [f"rolling_auc_{c}" for c in cols]
    ).drop_nulls(subset=[f"rolling_auc_{c}" for c in cols])

    if not was_an_id_col_present:
        # If we added an id column, we can drop the original columns
        result_df = result_df.drop(id_col)

    return result_df


def calculate_recovery_times(
    df: pl.DataFrame,
    id_col: str = "id",
    clock_col: str = "clock",
    cols: list = None,
    risk_threshold: float = 0.5,
) -> pl.DataFrame:
    """
    Calculate the average recovery times for patients to return below a defined threshold.

    Recovery time is calculated as the time elapsed from the first "un-normal" (above threshold)
    value to the next normal value. Multiple recovery periods are identified for each
    patient and column, and the mean recovery time is calculated as well as the total time above the threshold.
    Note: If the last value is above the threshold, it will not be counted as a recovery and the timeframe is not considered.

    Args:
        df (pl.DataFrame): The input DataFrame containing patient data.
        id_col (str): The column name that identifies unique patients (default is "id"). Not necessary if all data belongs to a single patient.
        clock_col (str): The column name that contains the timestamp or clock information (default is "clock").
        cols (list, optional): List of columns to calculate recovery times for. If None, all columns except the id_col and clock_col will be used.
        risk_threshold (float): The threshold value below which values are considered "normal" (default is 0.5).

    Returns:
        pl.DataFrame: A DataFrame with recovery time statistics for each patient and column.
                     Contains columns: id, column_name, mean_recovery_time, recovery_count, total_above_threshold_time
    """
    if clock_col not in df.columns:
        raise ValueError(
            f"Column '{clock_col}' must be present in the DataFrame, as a order should be defined. Clock must either be a datetime or an integer column."
        )

    if not cols:
        cols = [c for c in df.columns if c != id_col and c != clock_col]

    if id_col not in df.columns:
        # Add id column if not present
        was_an_id_col_present = False
        df = _generate_id_col(df, id_col)
    else:
        was_an_id_col_present = True

    df = df.sort([id_col, clock_col])

    # Convert clock to numeric if it's datetime for time calculations
    if df[clock_col].dtype == pl.Datetime:
        df = df.with_columns(
            pl.col(clock_col).dt.timestamp("ms").alias(f"{clock_col}_numeric")
        )
        clock_numeric_col = f"{clock_col}_numeric"
    else:
        df = df.with_columns(
            pl.col(clock_col).cast(pl.Int64).alias(f"{clock_col}_numeric")
        )
        clock_numeric_col = f"{clock_col}_numeric"

    recovery_results = []

    for col in cols:
        # Create a working dataframe for this column
        work_df = df.select([id_col, clock_col, clock_numeric_col, col]).drop_nulls(
            subset=[col]
        )

        # Mark values as above/below threshold
        work_df = work_df.with_columns(
            (pl.col(col) >= risk_threshold).alias("above_threshold")
        )

        # Group by patient
        for patient_id in work_df[id_col].unique():
            patient_df = work_df.filter(pl.col(id_col) == patient_id).sort(clock_col)

            if patient_df.height < 2:
                continue

            # Find recovery periods
            recovery_times = []
            above_threshold_start = None
            total_above_threshold_time = 0

            for i in range(len(patient_df)):
                current_row = patient_df.row(i)
                current_time = current_row[
                    patient_df.get_column_index(clock_numeric_col)
                ]
                is_above = current_row[patient_df.get_column_index("above_threshold")]

                if is_above and above_threshold_start is None:
                    # Start of an above-threshold period = the first time above threshold
                    above_threshold_start = current_time
                elif not is_above and above_threshold_start is not None:
                    # End of an above-threshold period (recovery) = when it goes below threshold
                    recovery_time = current_time - above_threshold_start
                    recovery_times.append(recovery_time)
                    total_above_threshold_time += recovery_time
                    above_threshold_start = None

            # Calculate statistics
            if recovery_times:
                mean_recovery_time = np.mean(recovery_times)
                recovery_count = len(recovery_times)

                # Convert back to appropriate time units if original was datetime
                if df[clock_col].dtype == pl.Datetime:
                    mean_recovery_time = (
                        mean_recovery_time / 1000
                    )  # Convert ms to seconds
                    total_above_threshold_time = total_above_threshold_time / 1000

                recovery_results.append(
                    {
                        id_col: patient_id,
                        "column_name": col,
                        "mean_recovery_time": mean_recovery_time,
                        "recovery_count": recovery_count,
                        "total_above_threshold_time": total_above_threshold_time,
                    }
                )

    if not recovery_results:
        # Return empty dataframe with correct schema if no results
        return pl.DataFrame(
            {
                id_col: [],
                "column_name": [],
                "mean_recovery_time": [],
                "recovery_count": [],
                "total_above_threshold_time": [],
            }
        ).with_columns(
            [
                pl.col(id_col).cast(df[id_col].dtype),
                pl.col("column_name").cast(pl.Utf8),
                pl.col("mean_recovery_time").cast(pl.Float64),
                pl.col("recovery_count").cast(pl.Int64),
                pl.col("total_above_threshold_time").cast(pl.Float64),
            ]
        )

    result_df = pl.DataFrame(recovery_results)

    if not was_an_id_col_present:
        # If we added an id column, we can drop the original columns
        result_df = result_df.drop(id_col)

    return result_df


def _generate_id_col(
    df: pl.DataFrame, id_col: str = "id", id_value: int = "default_id"
) -> pl.DataFrame:
    """
    Ensure that the DataFrame has an 'id' column.
    If not, create a new 'id' column with sequential integers starting from 0.
    """
    if id_col not in df.columns:
        # Add an 'id' column with every entry having the same id
        df = df.with_columns(pl.lit(id_value).alias(id_col))
    return df


def _generate_clock_no_col(
    df, id_col: str = "id", clock_col: str = "clock"
) -> pl.DataFrame:
    df = df.sort([id_col, clock_col])
    df = df.with_columns(pl.cum_count(id_col).over(id_col).alias("clock_no"))
    return df


if __name__ == "__main__":
    # Example usage
    df = pl.DataFrame(
        {
            "patient": [
                "A",
                "A",
                "A",
                "A",
                "A",
                "A",
                "A",
                "A",
                "A",
                "B",
                "B",
                "B",
                "B",
                "B",
            ],
            "time": [
                "2023-01-01 00:00:00",
                "2023-01-01 00:05:00",
                "2023-01-01 00:10:00",
                "2023-01-01 00:15:00",
                "2023-01-01 00:20:00",
                "2023-01-01 00:25:00",
                "2023-01-01 00:30:00",
                "2023-01-01 00:35:00",
                "2023-01-01 00:40:00",
                "2023-02-01 00:00:00",
                "2023-02-01 00:05:00",
                "2023-02-01 00:10:00",
                "2023-02-01 00:15:00",
                "2023-02-01 00:20:00",
            ],
            "heart_rate": [60, 85, 90, None, 65, 95, 88, 70, 62, 80, 95, None, 75, 70],
            "blood_pressure": [
                120,
                130,
                110,
                125,
                115,
                135,
                140,
                118,
                115,
                135,
                145,
                100,
                130,
                130,
            ],
        }
    ).with_columns(
        [
            pl.col("time").str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M:%S"),
        ]
    )

    pl.Config.set_tbl_cols(25)

    print("=== Rolling Features Example ===")
    static_features_df = rolling_features(
        df,
        id_col="patient",
        clock_col="time",
        cols=["blood_pressure"],
        risk_threshold=125,
    )
    print(static_features_df)

    print("\n=== Rolling AUC Example ===")
    auc = rolling_area_under_the_curve(
        df, id_col="patient", clock_col="time", cols=["heart_rate", "blood_pressure"]
    )
    print(auc)

    print("\n=== Recovery Times Example ===")
    print("Heart rate recovery times (threshold=80):")
    recovery_times_hr = calculate_recovery_times(
        df, id_col="patient", clock_col="time", cols=["heart_rate"], risk_threshold=80
    )
    print(recovery_times_hr)

    print("\nBlood pressure recovery times (threshold=125):")
    recovery_times_bp = calculate_recovery_times(
        df,
        id_col="patient",
        clock_col="time",
        cols=["blood_pressure"],
        risk_threshold=125,
    )
    print(recovery_times_bp)
