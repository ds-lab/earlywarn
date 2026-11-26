# %%
import earlywarn.params as params
from earlywarn.scoring.ews import EWSScorer
from earlywarn.analytics.analyze_ews import run_ews_distribution_analysis
import polars as pl

EWS = "NEWS"
mission_id = "patient_id"
clock_col = "clock"
sample_df = params.EXAMPLES.EXAMPLE_VITALS_DF

scorer = EWSScorer(
    ruleset_name=EWS,
    strict=False,
    suppress_warnings=True,
    normalize=False,
    aliases={"id": "patient_id"},
    add_directionality=True
)

scored_df = scorer.score(sample_df)
print(scored_df)

# %%
res = run_ews_distribution_analysis(scored_df, mission_id, clock_col, mode="d")
print(res)


