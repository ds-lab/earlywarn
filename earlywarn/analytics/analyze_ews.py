from typing import Literal
import earlywarn

import polars as pl


# =============================================================================
# Configuration
# =============================================================================

DurationBin = Literal["05-10 mins", "10-20 mins", "20-45 mins", "45-90 mins", "90+ mins"]

DURATION_BINS: list[tuple[float, float, DurationBin]] = [
    (5, 10, "05-10 mins"),
    (10, 20, "10-20 mins"),
    (20, 45, "20-45 mins"),
    (45, 90, "45-90 mins"),
    (90, float("inf"), "90+ mins"),
]



def _build_duration_bin_expr(
    duration_col: str,
    bins: list[tuple[float, float, str]],
) -> pl.Expr:
    """Build expression to categorize duration into bins."""
    expr = pl.when(pl.lit(False)).then(pl.lit(""))

    for min_val, max_val, label in bins:
        condition = (pl.col(duration_col) >= min_val) & (pl.col(duration_col) < max_val)
        expr = expr.when(condition).then(pl.lit(label))

    return expr.otherwise(pl.lit(None)).alias("duration_bin")


def aggregate_to_missions(
    df: pl.DataFrame,
    mission_col: str = "id",
    duration_col: str = "duration_minutes"
) -> pl.DataFrame:
    """
    Aggregate vital sign data to mission level with duration bins.

    A mission is triggered for a vital if ANY measurement was outside bounds.

    Parameters
    ----------
    df : pl.DataFrame
        DataFrame with trigger columns (from add_trigger_columns).
    mission_col : str
        Column identifying the mission.
    duration_col : str
        Column containing duration in minutes.
    analysis_cols : list[str], optional
        List of vital sign column names.
    duration_bins : list[tuple[float, float, str]], optional
        List of (min, max, label) tuples. Defaults to DURATION_BINS.

    Returns
    -------
    pl.DataFrame
        One row per mission with:
        - mission_col: Mission identifier
        - duration_bin: Duration category
        - {col}_low: True if ANY measurement was below lower bound
        - {col}_high: True if ANY measurement was above upper bound
        - {col}_triggered: True if ANY measurement was outside bounds
        - n_vitals_triggered: Count of vital types triggered
    """
    # Build aggregation
    agg_exprs = []
    for col in df.columns:
        if col in [mission_col, duration_col, "duration_bin"] or "total_score" in col:
            continue
            
        if col.endswith("_dir"):
            agg_exprs.extend([
                # count low 
                (pl.col(col) == "low").any().alias(f"{col}_low"),
                # count high
                (pl.col(col) == "high").any().alias(f"{col}_high"),
                # count any trigger
                (pl.col(col).is_in(["low", "high"])).any().alias(f"{col}_triggered"),
            ])
            continue
        else:
            agg_exprs.extend([
                # count score of 0, count score of 1, 2, 3
                (pl.col(col) == 0).any().alias(f"{col}_normal"),
                (pl.col(col) == 1).any().alias(f"{col}_1"),
                (pl.col(col) == 2).any().alias(f"{col}_2"),
                (pl.col(col) == 3).any().alias(f"{col}_3"),
            ])
    

    mission_df = df.group_by(mission_col, "duration_bin").agg(agg_exprs)
    
    return mission_df


# =============================================================================
# Step 3: Calculate percentages by group
# =============================================================================


def calculate_trigger_percentages(
    mission_df: pl.DataFrame,
    group_col: str = "duration_bin",
    analysis_cols: list[str] | None = None,
    mode: str = "a"
) -> pl.DataFrame:
    """
    Calculate trigger percentages grouped by a column.

    Parameters
    ----------
    mission_df : pl.DataFrame
        Mission-level DataFrame (from aggregate_to_missions).
    group_col : str
        Column to group by.
    analysis_cols : list[str], optional
        List of vital sign column names.
    mode : str
        Mode for calculating percentages:
        - "a": Calculate percentage of missions with ANY trigger for each vital.
        - "d": Calculate percentage of missions with DIRECTIONAL trigger (low/high) for each vital.
        - "s": Calculate percentage of missions with SCORE trigger (1/2/3) for each vital.

    Returns
    -------
    pl.DataFrame
        Statistics per group:
        - group_col: Group identifier
        - count: Number of missions
        - {vital}_low_pct: % of missions below lower bound
        - {vital}_high_pct: % of missions above upper bound
        - single_trigger_pct: % with exactly 1 vital triggered
        - double_trigger_pct: % with 2+ vitals triggered
        - any_trigger_pct: % with at least 1 vital triggered
    """
    agg_exprs = [pl.len().alias("count")]

    relevant_suffixes = ("_low", "_high", "_triggered", "_normal", "_1", "_2", "_3")
    if mode == "d":
        relevant_suffixes = ("_low", "_high", "_normal")
    elif mode == "s":
        relevant_suffixes = ("_1", "_2", "_3")
    
    for col in mission_df.columns:
        if col == group_col:
            continue
        if not col.endswith(relevant_suffixes):
            continue
            
        agg_exprs.extend([
            (pl.col(col).mean() * 100).round(2).alias(f"{col}_pct"),
        ])

    return mission_df.group_by(group_col).agg(agg_exprs).sort(group_col)


def run_ews_distribution_analysis(
    mission_df: pl.DataFrame,
    id_col: str = "id",
    clock_col: str = "clock",
    mode: str = "a",
    datetime_format: str | None = None,
) -> pl.DataFrame:
    """
    Main script to execute the analysis.
    Parameters:
    - mission_df: DataFrame with one row per mission, including duration bins and trigger columns.
    - id_col: Column identifying the mission (e.g., patient_id).
    - clock_col: Column with timestamp or numeric time to calculate duration.
    - datetime_format: strftime format used to parse a string clock column
            (e.g. "%d%b%Y %H:%M:%S"). If None, the format is inferred.
    - mode: Mode for calculating percentages ("a", "d", "s").
            - "a": Calculate percentage of missions with ANY trigger for each vital.
            - "d": Calculate percentage of missions with DIRECTIONAL trigger (low/high) for each vital.
            - "s": Calculate percentage of missions with SCORE trigger (1/2/3) for each vital.
    Returns:
    - DataFrame with distribution of triggers by duration bin.
    """    
    # check type of clock_col and convert to datetime if needed
    if mission_df[clock_col].dtype == pl.String or mission_df[clock_col].dtype == pl.Utf8:        
        mission_df = mission_df.with_columns(
            pl.col(clock_col)
            .str.to_datetime(datetime_format)
            .alias(clock_col)
        )
    if mission_df[clock_col].dtype == pl.Datetime:
        mission_df = mission_df.with_columns(
            duration_minutes=(
                pl.col(clock_col).max().over(id_col)
                - pl.col(clock_col).min().over(id_col)
            ).dt.total_minutes()
        )
    elif mission_df[clock_col].dtype in [pl.Int64, pl.Float64]:
        # If clock is passed seconds or similar in numberic, get diff
        mission_df = mission_df.with_columns(
            duration_minutes=(
                pl.col(clock_col).max().over(id_col)
                - pl.col(clock_col).min().over(id_col)
            ) / 60 # assume clock is in seconds, convert to minutes
        )
    mission_df = mission_df.with_columns(_build_duration_bin_expr("duration_minutes", DURATION_BINS))
    mission_df = mission_df.drop(clock_col, "duration_minutes")
    
    n_before = mission_df.height
    mission_df = mission_df.filter(pl.col("duration_bin").is_not_null())
    n_after = mission_df.height
    print(f"Missions: {n_before} total, {n_after} with valid duration bin")
    
    mission_df = aggregate_to_missions(
        mission_df, id_col, clock_col
    )
    
    return calculate_trigger_percentages(mission_df, "duration_bin", mode=mode)
    

# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    pl.Config.set_tbl_cols(100)
    EWS = "NEWS"
    mission_id = "patient_id"
    clock_col = "clock"
    sample_df = earlywarn.params.EXAMPLES.EXAMPLE_VITALS_DF

    scorer = earlywarn.scoring.ews.EWSScorer(
        ruleset_name=EWS,
        strict=False,
        suppress_warnings=True,
        normalize=False,
        aliases={"id": mission_id, "clock": clock_col},
        add_directionality=True
    )

    scored_df = scorer.score(sample_df)

    print("Sample Data:")
    print(scored_df)
    print()

    distribution_df = run_ews_distribution_analysis(scored_df, mission_id, clock_col, mode="d")
    print("Distribution of triggers by duration bin:")
    print(distribution_df)
