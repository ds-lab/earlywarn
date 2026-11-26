import os
from clickhouse_driver import Client
from dotenv import load_dotenv
import polars as pl

load_dotenv()

CH_HOST = os.environ.get('CLICKHOUSE_HOST', 'localhost')  # ClickHouse instance with MIMIC-III loaded as database 'mimic3'

def get_clickhouse_client(database: str, user:str = 'default', password: str = os.environ['CLICKHOUSE_DEFAULT_PASSWORD']):
    client = Client(
        host=CH_HOST,
        user=user,
        password=password,
        database=database,
    )
    return client



client = get_clickhouse_client(database="mimic3", user="default", password=os.environ['CLICKHOUSE_DEFAULT_PASSWORD'])

# cohort filtering, time-binning (hourly), and pivoting the vital signs.
query = """
WITH first_admissions AS (
    -- Get only the first ICU admission per patient
    SELECT argMin(ICUSTAY_ID, INTIME) AS id
    FROM mimic3.ICUSTAYS
    GROUP BY SUBJECT_ID
),
cohort AS (
    -- Filter for Adults, MICU only, and Length of Stay >= 24 hours
    SELECT
        i.ICUSTAY_ID AS id,
        i.INTIME
    FROM mimic3.ICUSTAYS i
    JOIN mimic3.PATIENTS p ON i.SUBJECT_ID = p.SUBJECT_ID
    WHERE i.ICUSTAY_ID IN first_admissions
      AND i.FIRST_CAREUNIT = 'MICU'
      AND i.LOS >= 1.0
      AND dateDiff('year', p.DOB, i.INTIME) >= 18
),
vitals_hourly AS (
    -- Extract vitals for the first 24 hours and bin them by hour
    SELECT
        c.id,
        dateDiff('hour', c.INTIME, v.CHARTTIME) AS clock,
        v.ITEMID,
        v.VALUENUM
    FROM cohort c
    JOIN mimic3.CHARTEVENTS v ON c.id = v.ICUSTAY_ID
    WHERE v.CHARTTIME >= c.INTIME
      AND v.CHARTTIME <= c.INTIME + INTERVAL 24 HOUR
      AND v.VALUENUM IS NOT NULL
      AND v.ERROR IS NOT DISTINCT FROM 0
      -- Filter for specific ITEMIDs (CareVue + MetaVision mapped) https://pages.doit.wisc.edu/JLMARTIN22/mimic-code/-/blob/10e415273c67fa458d89bbdfc06af2a5d654293d/mimic-iii/concepts/firstday/vitals_first_day.sql
      AND v.ITEMID IN (
          211, 220045,                                 -- Heart Rate
          618, 615, 220210, 224690,                    -- Respiratory Rate
          676, 223762, 678, 223761,                    -- Temperature (C and F)
          51, 442, 455, 6701, 220179, 220050,          -- Systolic BP
          646, 220277                                  -- SpO2
      )
)
-- Aggregate and pivot the data into the format earlywarn expects
SELECT
    id,
    clock,
    avgIf(VALUENUM, ITEMID IN (211, 220045)) AS hr,
    avgIf(VALUENUM, ITEMID IN (618, 615, 220210, 224690)) AS respiratory_rate,
    -- Handle Temperature conversion from Fahrenheit to Celsius on the fly
    avgIf(
        CASE WHEN ITEMID IN (678, 223761) THEN (VALUENUM - 32) * 5/9 ELSE VALUENUM END,
        ITEMID IN (676, 223762, 678, 223761)
    ) AS temperature,
    avgIf(VALUENUM, ITEMID IN (51, 442, 455, 6701, 220179, 220050)) AS systolic_bp,
    avgIf(VALUENUM, ITEMID IN (646, 220277)) AS oxygen_saturation
FROM vitals_hourly
GROUP BY id, clock
ORDER BY id, clock
"""

print("Extracting cohort and binning time-series data. This might take a moment...")
data, columns = client.execute(query, with_column_types=True)

# %%
# Map the ClickHouse results to a Polars DataFrame
df = pl.DataFrame(data, schema=[col[0] for col in columns], orient="row")

# Replace any SQL-generated NaNs with Polars Nulls (earlywarn expects nulls for its imputation)
df = df.fill_nan(None)

print(f"Extraction complete! Unique patients: {df['id'].n_unique()}")
print(f"Total time-series rows: {df.height}")
print(df.head(10))

# %% drop missions with less than 100% of the hours (100% = 24 hours out of 24)
df = df.group_by("id").agg(pl.len().alias("hours_recorded")).filter(pl.col("hours_recorded") >= 24).select("id").join(df, on="id", how="inner")
print(df.height, f"Unique patients: {df['id'].n_unique()}")

# %%
# Apply earlywarn's EWSScorer to the MIMIC-III cohort
from earlywarn.scoring.ews import EWSScorer

scorer = EWSScorer(
    ruleset_name="NEWS",
    strict=False,
    suppress_warnings=True,
    normalize=True,
    aliases={"id": "patient_id"},
    add_directionality=False
)

scored_df = scorer.score(df)
print(scored_df.head(10))