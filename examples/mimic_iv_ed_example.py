# %%
import os
import earlywarn
import polars as pl

aliases = earlywarn.rulesets.NEWS.get_alias_template()
pl.Config.set_tbl_cols(25)
pl.Config.set_tbl_rows(20)
df = pl.read_csv(
    os.environ.get("MIMIC_IV_ED_VITALSIGN_CSV", "mimic-iv-ed-2.2/ed/vitalsign.csv")
)  # path to the MIMIC-IV-ED vitalsign.csv (PhysioNet credentialed access)
print(df.head())

# %%
scored_batch = earlywarn.scoring.batch_score.score(
    df,
    normalize=True,
    ruleset_name="NEWS",
    strict=False,
    aliases={
        "respiratory_rate": "resprate",
        "oxygen_saturation": "o2sat",
        "systolic_bp": "sbp",
        "heart_rate": "heartrate",
        "temperature": "temperature",
        # "avpu": "pain",
        "id": "stay_id",
        "clock": "charttime",
    },
)
# %%
scorer = earlywarn.scoring.ews.EWSScorer(
    ruleset_name="NEWS",
    aliases={
        "respiratory_rate": "resprate",
        "oxygen_saturation": "o2sat",
        "systolic_bp": "sbp",
        "heart_rate": "heartrate",
        "temperature": "temperature",
        # "avpu": "pain",
        "id": "stay_id",
        "clock": "charttime",
    },
    suppress_warnings=True,
)

# Take the first 10 rows (timestamps) from the DataFrame
subset_df = df.head(10)
# %%
# A list to collect the results
results = []

# Iterate over the subset DataFrame row by row
print("--- Scoring first 10 rows sequentially ---")
for row in subset_df.iter_rows(named=True):
    scored_row = scorer.score_row(row)
    results.append(scored_row)
    print(f"Scored Row: {scored_row}")

# Convert the list of dictionaries back to a DataFrame to see the final result
results_df = pl.DataFrame(results)

print("\n--- Final DataFrame of first 10 scored rows ---")
print(results_df)
# %%
features_res = earlywarn.features.rolling_features(
    scored_batch,
    id_col="stay_id",
    clock_col="charttime",
    cols=["NEWS_total_score_normalized"],
    rolling_window_size=None,
)
print("\n--- Rolling features for first 10 rows ---")
print(features_res.head(10))
# %%
