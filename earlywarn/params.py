import polars as pl


class EXAMPLES:
    # Test Case 1: Complete missing data rows and sparse data
    MISSING_DATA_DF = pl.DataFrame(
        {
            "patient_id": [1, 1, 1, 1, 2, 2, 2, 2, 2],
            "heart_rate": [80, None, None, 75, None, None, None, 120, None],
            "systolic_bp": [120, None, None, None, 150, None, None, None, 140],
            "temperature": [36.5, None, None, 37.0, None, None, None, None, 38.0],
            "clock": [
                "2023-01-01 00:00:00",
                "2023-01-01 01:00:00",
                "2023-01-01 02:00:00",
                "2023-01-01 03:00:00",
                "2023-01-01 00:00:00",
                "2023-01-01 01:00:00",
                "2023-01-01 02:00:00",
                "2023-01-01 03:00:00",
                "2023-01-01 04:00:00",
            ],
        }
    ).with_columns(pl.col("clock").str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S"))

    # Test Case 2: Integer millisecond timestamps
    INTEGER_CLOCK_DF = pl.DataFrame(
        {
            "patient_id": [1, 1, 1, 1, 2, 2, 2],
            "heart_rate": [70, 85, 90, 95, 80, None, 110],
            "systolic_bp": [110, 120, None, 130, 140, 150, 160],
            "temperature": [36.0, 36.5, 37.0, None, 37.5, 38.0, 38.5],
            "clock": [
                0,
                300000,
                600000,
                900000,
                0,
                300000,
                600000,
            ],  # 5-minute intervals in ms
        }
    )

    # Test Case 3: Single patient without ID column
    SINGLE_PATIENT_DF = pl.DataFrame(
        {
            "heart_rate": [75, 80, None, 85, 90],
            "systolic_bp": [115, None, 125, 130, 135],
            "temperature": [36.2, 36.5, 36.8, None, 37.1],
            "clock": [
                "2023-01-01 08:00:00",
                "2023-01-01 08:15:00",
                "2023-01-01 08:30:00",
                "2023-01-01 08:45:00",
                "2023-01-01 09:00:00",
            ],
        }
    ).with_columns(pl.col("clock").str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S"))

    # Test Case 4: Duplicate timestamps (should trigger warnings/errors)
    DUPLICATE_TIMESTAMPS_DF = pl.DataFrame(
        {
            "patient_id": [1, 1, 1, 1, 2, 2, 2],
            "heart_rate": [70, 75, 80, 85, 90, 95, 100],
            "systolic_bp": [110, 115, 120, 125, 130, 135, 140],
            "temperature": [36.0, 36.2, 36.4, 36.6, 36.8, 37.0, 37.2],
            "clock": [
                "2023-01-01 10:00:00",
                "2023-01-01 10:00:00",
                "2023-01-01 10:15:00",  # duplicate for patient 1
                "2023-01-01 10:30:00",
                "2023-01-01 11:00:00",
                "2023-01-01 11:00:00",  # duplicate for patient 2
                "2023-01-01 11:15:00",
            ],
        }
    ).with_columns(pl.col("clock").str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S"))

    # Test Case 5: Empty DataFrame
    EMPTY_DF = pl.DataFrame(
        {
            "patient_id": [],
            "heart_rate": [],
            "systolic_bp": [],
            "temperature": [],
            "clock": [],
        },
        schema={
            "patient_id": pl.Int64,
            "heart_rate": pl.Float64,
            "systolic_bp": pl.Float64,
            "temperature": pl.Float64,
            "clock": pl.Datetime,
        },
    )

    # Test Case 6: Single row DataFrame
    SINGLE_ROW_DF = pl.DataFrame(
        {
            "patient_id": [1],
            "heart_rate": [80],
            "systolic_bp": [120],
            "temperature": [36.5],
            "clock": ["2023-01-01 12:00:00"],
        }
    ).with_columns(pl.col("clock").str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S"))

    # Test Case 7: Out-of-order timestamps
    OUT_OF_ORDER_DF = pl.DataFrame(
        {
            "patient_id": [1, 1, 1, 1, 1, 2, 2, 2, 2],
            "heart_rate": [70, 85, 75, 90, 80, 95, 105, 100, 110],
            "systolic_bp": [110, 125, 115, 130, 120, 135, 145, 140, 150],
            "temperature": [36.0, 36.8, 36.4, 37.0, 36.6, 37.2, 37.8, 37.5, 38.0],
            "clock": [
                "2023-01-01 14:00:00",
                "2023-01-01 14:30:00",
                "2023-01-01 14:15:00",  # out of order
                "2023-01-01 14:45:00",
                "2023-01-01 14:20:00",
                "2023-01-01 15:00:00",
                "2023-01-01 15:30:00",
                "2023-01-01 15:15:00",
                "2023-01-01 15:45:00",
            ],  # out of order
        }
    ).with_columns(pl.col("clock").str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S"))

    # Test Case 8: Extreme values
    EXTREME_VALUES_DF = pl.DataFrame(
        {
            "patient_id": [1, 1, 1, 1, 2, 2, 2, 2],
            "heart_rate": [
                0,
                300,
                1,
                250,
                None,
                40,
                180,
                350,
            ],  # extreme low/high values
            "systolic_bp": [50, 300, 60, 280, 70, None, 200, 400],
            "temperature": [30.0, 45.0, 32.0, 42.0, None, 35.0, 39.0, 44.0],
            "clock": [
                "2023-01-01 16:00:00",
                "2023-01-01 16:15:00",
                "2023-01-01 16:30:00",
                "2023-01-01 16:45:00",
                "2023-01-01 17:00:00",
                "2023-01-01 17:15:00",
                "2023-01-01 17:30:00",
                "2023-01-01 17:45:00",
            ],
        }
    ).with_columns(pl.col("clock").str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S"))

    # Test Case 9: All null values for some parameters
    ALL_NULL_PARAMS_DF = pl.DataFrame(
        {
            "patient_id": [1, 1, 1, 1, 2, 2, 2],
            "heart_rate": [80, 85, 90, 95, 100, 105, 110],
            "systolic_bp": [None, None, None, None, None, None, None],  # all null
            "temperature": [36.0, None, None, None, 37.0, None, None],
            "respiratory_rate": [None, None, None, None, None, None, None],  # all null
            "clock": [
                "2023-01-01 18:00:00",
                "2023-01-01 18:15:00",
                "2023-01-01 18:30:00",
                "2023-01-01 18:45:00",
                "2023-01-01 19:00:00",
                "2023-01-01 19:15:00",
                "2023-01-01 19:30:00",
            ],
        }
    ).with_columns(pl.col("clock").str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S"))

    # Test Case 10: Non-standard column names (for alias testing)
    ALIAS_TEST_DF = pl.DataFrame(
        {
            "id": [1, 1, 1, 2, 2, 2],
            "hr": [70, 80, 90, 85, 95, 105],  # heart_rate alias
            "bp_sys": [110, 120, 130, 125, 135, 145],  # systolic_bp alias
            "temp": [36.0, 36.5, 37.0, 36.8, 37.2, 37.5],  # temperature alias
            "timestamp": [
                "2023-01-01 20:00:00",
                "2023-01-01 20:15:00",
                "2023-01-01 20:30:00",
                "2023-01-01 20:00:00",
                "2023-01-01 20:15:00",
                "2023-01-01 20:30:00",
            ],
        }
    ).with_columns(pl.col("timestamp").str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S"))

    # Test Case 11: Large time gaps
    LARGE_TIME_GAPS_DF = pl.DataFrame(
        {
            "patient_id": [1, 1, 1, 1, 2, 2, 2],
            "heart_rate": [75, 80, 85, 90, 95, 100, 105],
            "systolic_bp": [115, 120, 125, 130, 135, 140, 145],
            "temperature": [36.2, 36.5, 36.8, 37.1, 37.4, 37.7, 38.0],
            "clock": [
                "2023-01-01 21:00:00",
                "2023-01-01 23:00:00",
                "2023-01-02 05:00:00",  # 2h, 6h gaps
                "2023-01-02 21:00:00",
                "2023-01-01 22:00:00",
                "2023-01-02 10:00:00",  # 16h, 12h gaps
                "2023-01-02 22:30:00",
            ],
        }
    ).with_columns(pl.col("clock").str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S"))

    # Test Case 12: Mixed data frequency (irregular intervals)
    IRREGULAR_INTERVALS_DF = pl.DataFrame(
        {
            "patient_id": [1, 1, 1, 1, 1, 1, 2, 2, 2, 2],
            "heart_rate": [70, 75, 80, 85, 90, 95, 100, 105, 110, 115],
            "systolic_bp": [110, 115, 120, 125, 130, 135, 140, 145, 150, 155],
            "temperature": [36.0, 36.2, 36.4, 36.6, 36.8, 37.0, 37.2, 37.4, 37.6, 37.8],
            "clock": [
                0,
                60000,
                180000,
                240000,
                900000,
                1200000,  # 1m, 2m, 1m, 11m, 5m intervals
                0,
                30000,
                90000,
                450000,
            ],  # 30s, 1m, 6m intervals
        }
    )
    
    # Test Case 13: Data with all parameters present but no clock column
    NO_CLOCK_DF = pl.DataFrame(
        {
            "patient_id": [1, 1, 1, 2, 2, 2],
            "heart_rate": [70, 75, 80, 85, 90, 95],
            "systolic_bp": [110, 115, 120, 50, 130, 135],
            "temperature": [36.0, 36.2, 33.4, 36.6, 36.8, 37.0],
        }
    )
    
    # Test Case 14: Perfect normal data
    EXAMPLE_VITALS_DF = pl.DataFrame(
        {
            "patient_id": [1, 1, 1, 1, 2, 2, 2, 2],
            "heart_rate": [80, 82, 78, 85, 90, 88, 92, 95],
            "systolic_bp": [120, 118, 122, 125, 130, 128, 132, 135],
            "temperature": [36.5, 36.6, 36.4, 36.7, 37.0, 36.9, 37.1, 37.2],
            "clock": [
                "2023-01-01 00:00:00",
                "2023-01-01 01:00:00",
                "2023-01-01 02:00:00",
                "2023-01-01 03:00:00", 
                "2023-01-01 04:00:00",
                "2023-01-01 05:00:00",
                "2023-01-01 06:00:00",
                "2023-01-01 07:00:00",
            ],
        }
    ).with_columns(pl.col("clock").str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S"))