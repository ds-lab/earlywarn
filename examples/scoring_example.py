# %%
from earlywarn.scoring.batch_score import score
from earlywarn.scoring.ews import EWSScorer
import polars as pl

# %%
df = pl.DataFrame(
    {
        "id": [1, 2],
        "hr": [110, 120],
        "respiratory_rate": [3, None],
        "temperature": [37.5, 38.0],
        "systolic_bp": [90, 80],
        # "oxygen_saturation": [95, 92],
        "avpu": ["alert", "alert"],
        "clock": [0, 1],
    }
)
# %% Score with NEWS ruleset
res = score(
    df,
    ruleset_name="BP",
    custom_ruleset_path="custom_rulesets/custom.yaml",
    strict=False,
    aliases={"sbp": "systolic_bp"},
)
print(res)
# %% Score with all rulesets
# This example shows how to compute scores for multiple rulesets and join them into a single DataFrame.
for ruleset in [
    "NEWS",
    "MEWS",
    "qSOFA",
    "ViEWS",
    "CEWS",
    "SEWS",
    "Worthing",
    "RAPS",
    "GMEWS",
]:
    print(f"Scoring with ruleset: {ruleset}")
    scored_df = score(df, ruleset_name=ruleset, custom_ruleset_path=None, strict=False)

    if ruleset == "NEWS":
        all_scores_df = scored_df
        continue

    # Join safely
    all_scores_df = all_scores_df.join(
        scored_df, on=["id", "clock"], how="inner", suffix=f"_{ruleset}"
    )

pl.Config.set_tbl_cols(100)
print(all_scores_df)

# %%
# Alternatively scoring using EWSScorer
scorer = EWSScorer(
    ruleset_name="NEWS",
    aliases={
        "heart_rate": "hr",
    },
    suppress_warnings=True,
)

res = score(df, "NEWS", aliases=scorer.aliases)
print(res)
