import numpy as np
import polars as pl

_INTEGER_DTYPES = {
    pl.Int8,
    pl.Int16,
    pl.Int32,
    pl.Int64,
    pl.UInt8,
    pl.UInt16,
    pl.UInt32,
    pl.UInt64,
}

_NUMERIC_DTYPES = _INTEGER_DTYPES | {pl.Float32, pl.Float64}

_META_COLS = {"id", "clock"}


def _value_columns(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in _META_COLS]


def _numeric_columns(df: pl.DataFrame) -> list[str]:
    return [c for c in _value_columns(df) if type(df.schema[c]) in _NUMERIC_DTYPES]


def _categorical_columns(df: pl.DataFrame) -> list[str]:
    numeric = set(_numeric_columns(df))
    return [c for c in _value_columns(df) if c not in numeric]


def _imputable_numeric_columns(group: pl.DataFrame, num_cols: list[str]) -> list[str]:
    """Return numeric columns that have at least one observed value in *group*."""
    null_counts = group.select(num_cols).null_count().row(0)
    return [c for c, n in zip(num_cols, null_counts) if n < group.height]


def _restore_dtype(value, dtype):
    """Cast *value* (a ``pl.Series`` or ``pl.Expr``) back to *dtype*."""
    if type(dtype) in _INTEGER_DTYPES:
        value = value.round(0)
    return value.cast(dtype)


def _write_imputed_columns(
    group: pl.DataFrame, cols: list[str], mat: np.ndarray
) -> pl.DataFrame:
    """Write sklearn imputer output back, preserving each column's original dtype."""
    return group.with_columns(
        _restore_dtype(pl.Series(name=c, values=mat[:, i]), group.schema[c])
        for i, c in enumerate(cols)
    )


def forward_fill(df: pl.DataFrame) -> pl.DataFrame:
    """
    Perform forward fill imputation on a Polars DataFrame.
    """
    df = df.sort(["id", "clock"])
    return df.with_columns(
        pl.col(col).forward_fill().over("id") for col in _value_columns(df)
    )


def mean_fill(df: pl.DataFrame) -> pl.DataFrame:
    """
    Perform mean fill imputation on a Polars DataFrame per id.

    Integer columns are rounded and cast back to their dtype.
    """
    num_cols = set(_numeric_columns(df))
    return df.with_columns(
        pl.col(col).fill_null(
            _restore_dtype(pl.col(col).mean().over("id"), df.schema[col])
            if col in num_cols
            else pl.col(col).mean().over("id")
        )
        for col in _value_columns(df)
    )


def linear_fill(df: pl.DataFrame) -> pl.DataFrame:
    """
    Perform linear interpolation imputation on a Polars DataFrame per id.

    Numeric columns are filled with piecewise-linear interpolation over time
    (assuming the DataFrame is sorted by clock within each id). Leading and
    trailing gaps that interpolation cannot reach are handled by a subsequent
    forward-fill then backward-fill pass. Categorical columns receive a plain
    forward-fill fallback.
    """
    df = df.sort(["id", "clock"])
    num_cols = _numeric_columns(df)
    cat_cols = _categorical_columns(df)
    orig_int_dtypes = {
        c: df.schema[c] for c in num_cols if type(df.schema[c]) in _INTEGER_DTYPES
    }

    exprs = []
    for c in num_cols:
        exprs.append(
            pl.col(c).interpolate(method="linear").over("id").alias(c)
        )
    for c in cat_cols:
        exprs.append(
            pl.col(c).forward_fill().over("id").alias(c)
        )

    df = df.with_columns(exprs)

    # Mop up leading/trailing nulls that interpolation leaves untouched
    ffill_exprs = [pl.col(c).forward_fill().over("id") for c in num_cols]
    df = df.with_columns(ffill_exprs)
    bfill_exprs = [pl.col(c).backward_fill().over("id") for c in num_cols]
    df = df.with_columns(bfill_exprs)

    if orig_int_dtypes:
        df = df.with_columns(
            _restore_dtype(pl.col(c), dtype) for c, dtype in orig_int_dtypes.items()
        )

    return df


def running_mean_fill(df: pl.DataFrame) -> pl.DataFrame:
    """
    Causal mean imputation per id.

    A null at time t is filled with the mean of that column's values observed
    for the same id at ``clock <= t`` (running sum / running count). Observed
    values are never changed. Rows before a column's first observation stay
    null; there is no backward fill. Categorical columns are forward filled.
    Integer columns are rounded and cast back to their dtype.
    """
    df = df.sort(["id", "clock"], maintain_order=True)
    num_cols = _numeric_columns(df)
    cat_cols = _categorical_columns(df)

    for c in num_cols:
        value = pl.col(c).cast(pl.Float64)
        df = df.with_columns(
            value.cum_sum().forward_fill().over("id").alias("__sum"),
            value.is_not_null().cum_sum().over("id").alias("__count"),
        )
        # Rows with the same clock see each other's observations (clock <= t)
        df = df.with_columns(
            pl.col("__sum").last().over(["id", "clock"]),
            pl.col("__count").last().over(["id", "clock"]),
        )
        running_mean = pl.when(pl.col("__count") > 0).then(pl.col("__sum") / pl.col("__count"))
        df = df.with_columns(
            pl.col(c).fill_null(_restore_dtype(running_mean, df.schema[c]))
        )
        df = df.drop("__sum", "__count")

    for c in cat_cols:
        df = df.with_columns(pl.col(c).forward_fill().over("id"))

    return df


def linear_extrapolate_fill(df: pl.DataFrame, clamp: bool = True) -> pl.DataFrame:
    """
    Causal linear imputation per id: extrapolate the trend of past observations.

    For a null at time t, let (t1, v1) and (t2, v2), t1 < t2 <= t, be the last
    two observations of that column for the same id. The null is filled with
    ``v2 + (v2 - v1) * (t - t2) / (t2 - t1)``, using ``clock`` differences
    (numeric or temporal clocks). With only one prior observation it is
    carried forward; with none the row stays null. There is no backward fill
    and observed values are never changed.

    Parameters:
        clamp (bool): If True (default), clip each filled value to the
            [min, max] of the values observed for that id up to t, so a noisy
            slope over a long gap cannot produce implausible values.

    Categorical columns are forward filled. Integer columns are rounded and
    cast back to their dtype.
    """
    df = df.sort(["id", "clock"], maintain_order=True)
    num_cols = _numeric_columns(df)
    cat_cols = _categorical_columns(df)

    # Datetimes become integers (e.g. microseconds); only ratios of clock
    # differences are used, so the unit does not matter.
    clock = pl.col("clock")
    if df.schema["clock"].is_temporal():
        clock = clock.to_physical()

    for c in num_cols:
        value = pl.col(c).cast(pl.Float64)
        observed = value.is_not_null()
        observed_clock = pl.when(observed).then(clock)

        # (t2, v2): last observation so far. (t1, v1): the observation before
        # it, set at observed rows and carried forward below.
        df = df.with_columns(
            observed_clock.forward_fill().over("id").alias("__t2"),
            value.forward_fill().over("id").alias("__v2"),
            pl.when(observed).then(observed_clock.forward_fill().shift(1).over("id")).alias("__t1"),
            pl.when(observed).then(value.forward_fill().shift(1).over("id")).alias("__v1"),
            value.cum_min().forward_fill().over("id").alias("__min"),
            value.cum_max().forward_fill().over("id").alias("__max"),
        )
        df = df.with_columns(
            pl.col("__t1").forward_fill().over("id"),
            pl.col("__v1").forward_fill().over("id"),
        )
        # Rows with the same clock see each other's observations (clock <= t)
        df = df.with_columns(
            pl.col("__t2", "__v2", "__t1", "__v1", "__min", "__max").last().over(["id", "clock"])
        )

        t2 = pl.col("__t2")
        v2 = pl.col("__v2")
        t1 = pl.col("__t1")
        v1 = pl.col("__v1")
        # t1 == t2 only happens for duplicate clocks; then carry forward
        slope = (
            pl.when(t1.is_not_null() & (t2 != t1))
            .then((v2 - v1) / (t2 - t1).cast(pl.Float64))
            .otherwise(0.0)
        )
        fill = v2 + slope * (clock - t2).cast(pl.Float64)
        if clamp:
            fill = fill.clip(pl.col("__min"), pl.col("__max"))

        df = df.with_columns(pl.col(c).fill_null(_restore_dtype(fill, df.schema[c])))
        df = df.drop("__t2", "__v2", "__t1", "__v1", "__min", "__max")

    for c in cat_cols:
        df = df.with_columns(pl.col(c).forward_fill().over("id"))

    return df


def mice_fill(df: pl.DataFrame, max_iter: int = 10, random_state: int = 0) -> pl.DataFrame:
    """
    Perform MICE (Multiple Imputation by Chained Equations) per patient id.

    Uses ``sklearn.impute.IterativeImputer`` with ``max_iter=10`` and
    ``random_state=0`` by default. Imputation is performed independently
    within each id group to prevent cross-patient leakage. Categorical
    columns receive a forward-fill fallback.

    Requires scikit-learn >= 1.0.
    """
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401, PLC0415
    from sklearn.impute import IterativeImputer  # noqa: PLC0415

    df = df.sort(["id", "clock"])
    num_cols = _numeric_columns(df)
    cat_cols = _categorical_columns(df)

    groups = df.partition_by("id", maintain_order=True)
    imputed_groups = []

    for group in groups:
        if num_cols:
            imputable_cols = _imputable_numeric_columns(group, num_cols)
            has_nulls = group.select(imputable_cols).null_count().row(0) if imputable_cols else ()
            if imputable_cols and any(v > 0 for v in has_nulls) and group.height > 1:
                mat = group.select(imputable_cols).to_numpy(allow_copy=True).astype(float)
                imputer = IterativeImputer(max_iter=max_iter, random_state=random_state)
                mat = imputer.fit_transform(mat)
                group = _write_imputed_columns(group, imputable_cols, mat)

        if cat_cols:
            group = group.with_columns(
                pl.col(c).forward_fill() for c in cat_cols
            )

        imputed_groups.append(group)

    return pl.concat(imputed_groups)


def knn_fill(df: pl.DataFrame, n_neighbors: int = 5) -> pl.DataFrame:
    """
    Perform KNN imputation per patient id.

    Uses ``sklearn.impute.KNNImputer``. The effective ``n_neighbors`` is
    capped at ``(n_rows - 1)`` so single-row groups are left unchanged.
    Imputation is performed independently within each id group to prevent
    cross-patient leakage. Categorical columns receive a forward-fill fallback.

    Requires scikit-learn >= 1.0.
    """
    from sklearn.impute import KNNImputer  # noqa: PLC0415

    df = df.sort(["id", "clock"])
    num_cols = _numeric_columns(df)
    cat_cols = _categorical_columns(df)

    groups = df.partition_by("id", maintain_order=True)
    imputed_groups = []

    for group in groups:
        if num_cols:
            n_rows = group.height
            effective_k = min(n_neighbors, n_rows - 1)
            imputable_cols = _imputable_numeric_columns(group, num_cols)
            has_nulls = group.select(imputable_cols).null_count().row(0) if imputable_cols else ()
            if imputable_cols and any(v > 0 for v in has_nulls) and effective_k >= 1:
                mat = group.select(imputable_cols).to_numpy(allow_copy=True).astype(float)
                imputer = KNNImputer(n_neighbors=effective_k)
                mat = imputer.fit_transform(mat)
                group = _write_imputed_columns(group, imputable_cols, mat)

        if cat_cols:
            group = group.with_columns(
                pl.col(c).forward_fill() for c in cat_cols
            )

        imputed_groups.append(group)

    return pl.concat(imputed_groups)


_STRATEGIES = {
    "forward": forward_fill,
    "mean": mean_fill,
    "linear": linear_fill,
    "mice": mice_fill,
    "knn": knn_fill,
    "running-mean": running_mean_fill,
    "linear-extrapolate": linear_extrapolate_fill,
}


def impute(df: pl.DataFrame, strategy: str) -> pl.DataFrame:
    """
    Apply the specified imputation strategy to a Polars DataFrame.

    All strategies operate per patient (grouped by the ``id`` column) to
    prevent cross-patient leakage. Batch use only — ``EWSScorer`` continuous
    scoring supports ``"forward"`` only.

    Causal strategies (``"forward"``, ``"running-mean"``,
    ``"linear-extrapolate"``) fill a value at time t only from observations of
    the same id at ``clock <= t``, so imputing a frame and then truncating it
    at any time gives the same result as truncating first. Use them when the
    score at time t must not see the future. The other strategies
    (``"mean"``, ``"linear"``, ``"mice"``, ``"knn"``) use the whole
    trajectory, including values observed after t.

    Parameters:
        df (pl.DataFrame): Input DataFrame; must contain ``id`` and ``clock``
            columns alongside at least one vital-sign column.
        strategy (str): Imputation strategy. One of:
            - ``"forward"``  — carry the last observed value forward per id.
              Causal.
            - ``"running-mean"`` — fill nulls with the mean of the values
              observed so far (``clock <= t``) per id. Causal; rows before a
              column's first observation stay null. Categorical columns fall
              back to forward fill.
            - ``"linear-extrapolate"`` — extrapolate the line through the last
              two observations at or before t (time-weighted by ``clock``),
              clamped to the [min, max] observed so far; carries forward when
              only one observation exists. Causal; rows before a column's
              first observation stay null. Categorical columns fall back to
              forward fill.
            - ``"mean"``     — fill nulls with the per-id column mean over the
              whole trajectory.
            - ``"linear"``   — piecewise-linear interpolation per id (numeric
              columns) between the previous and the next observation;
              leading/trailing gaps are filled by forward then backward fill. Categorical columns fall back to forward fill.
            - ``"mice"``     — Multiple Imputation by Chained Equations via
              ``sklearn.impute.IterativeImputer`` (max_iter=10,
              random_state=0). Categorical columns fall back to forward fill.
            - ``"knn"``      — k-Nearest Neighbours imputation via
              ``sklearn.impute.KNNImputer`` (n_neighbors=5, capped at
              n_rows-1). Categorical columns fall back to forward fill.

    Returns:
        pl.DataFrame: The imputed DataFrame.

    Raises:
        ValueError: If an unknown strategy name is given.
    """
    fn = _STRATEGIES.get(strategy)
    if fn is None:
        raise ValueError(
            f"Unsupported imputation strategy: '{strategy}'. "
            f"Choose one of: {sorted(_STRATEGIES.keys())}"
        )
    return fn(df)


if __name__ == "__main__":
    df = pl.DataFrame(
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

    print("Original DataFrame:")
    print(df)

    for s in ("forward", "running-mean", "linear-extrapolate", "mean", "linear", "mice", "knn"):
        print(f"\nImputed DataFrame ({s}):")
        print(impute(df, strategy=s))
