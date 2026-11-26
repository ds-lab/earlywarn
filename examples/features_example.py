# %%
import earlywarn.params as params
from earlywarn.features import features
from earlywarn.scoring.ews import EWSScorer
import polars as pl

pl.Config.set_tbl_cols(100)
pl.Config.set_tbl_rows(20)

scorer = EWSScorer(
    ruleset_name="NEWS",
    strict=False,
    suppress_warnings=True,
    normalize=True,
    aliases={"id": "patient_id"},
)

scored_df = scorer.score(params.EXAMPLES.EXAMPLE_VITALS_DF)
print(scored_df)

# %% Example of rolling features
res = features.rolling_features(
    scored_df,
    id_col="patient_id",
    cols=["NEWS_total_score_normalized"],
    rolling_window_size=None,
    risk_threshold=0.5,
)
print(res.filter(pl.col("patient_id") == 2))

res = features.rolling_area_under_the_curve(
    scored_df,
    id_col="patient_id",
    cols=["NEWS_total_score_normalized"],
    rolling_window_size=3,
)

print(res.filter(pl.col("patient_id") == 2))

res = features.calculate_recovery_times(
    scored_df,
    id_col="patient_id",
    clock_col="clock",
    cols=["NEWS_total_score_normalized"],
    risk_threshold=0.5,
)
print(res.filter(pl.col("patient_id") == 2))
# %%
