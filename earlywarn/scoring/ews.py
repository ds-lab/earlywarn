import polars as pl
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Union
from earlywarn.rulesets.config_loader import _load_ruleset_config
from earlywarn.preprocessing.validation import validate_input_data
from earlywarn.scoring.batch_score import _get_parameter_score, score, _get_parameter_direction, _get_zero_range_bounds
from earlywarn.scoring.utils import _rename_back_aliases

# TODO: also store all previous values so that e.g. mean imputation can be used ?


class EWSScorer:
    """
    A class for continuous, stateful scoring of Early Warning Scores.

    This scorer maintains state between calls, making it suitable for
    real-time or sequential data processing where imputation strategies
    like 'forward fill' are needed. It processes one data row at a time.

    Attributes:
        ruleset_name (str): The name of the scoring ruleset.
        ruleset_definition (dict): The loaded configuration for the ruleset.
        last_valid_values (dict): A dictionary to store the last known valid
                                  values for each patient ID, used for imputation.
    """

    def __init__(
        self,
        ruleset_name: str = None,
        custom_ruleset_path: Union[str, Path] = None,
        strict: bool = False,
        aliases: dict = None,
        imputation_strategy: str = None,
        normalize: bool = False,
        score_gap_strategy: str = None,
        suppress_warnings: bool = False,
        add_directionality: bool = False,
        keep_only_scored_columns: bool = False
    ):
        """
        Initializes the EWSScorer.

        Args:
            ruleset_name (str): The name of the scoring ruleset to use.
            custom_ruleset_path (Union[str, Path], optional): Path to a custom ruleset file.
            aliases (dict, optional): A dictionary mapping column names in the input data
                                      to their corresponding names in the ruleset.
                                      Example: {'hr': 'heart_rate'}.
            imputation_strategy (str, optional): Imputation strategy. Currently supports 'forward'.
            normalize (bool, optional): Whether to normalize the score.
            score_gap_strategy (str, optional): Strategy for handling missing values in scoring.
            suppress_warnings (bool, optional): Whether to suppress warnings during validation.
            add_directionality (bool, optional): Whether to add directionality indicators for each parameter.
        """
        self.ruleset_name = ruleset_name
        self.aliases = aliases or {}
        self.imputation_strategy = imputation_strategy
        self.normalize = normalize
        self.custom_ruleset_path = custom_ruleset_path
        self.ruleset_name = ruleset_name
        self.add_directionality = add_directionality
        self.keep_only_scored_columns = keep_only_scored_columns
        self.score_gap_strategy = score_gap_strategy
        if self.ruleset_name or self.custom_ruleset_path:
            self.ruleset_definition = _load_ruleset_config(
                ruleset_name, custom_ruleset_path
            )
        else:
            self.ruleset_definition = None
        self.last_valid_values = {}  # state for imputation, e.g. {id: {col: value, ...}}
        self.strict = strict
        self.suppress_warnings = suppress_warnings

    def score_row(
        self,
        row: Union[dict, pd.Series],
        ruleset_name: str = None,
        custom_ruleset_path: Union[str, Path] = None,
    ) -> dict:
        """
        Scores a single row of data, applying stateful imputation if configured.

        Args:
            row (Union[dict, pd.Series]): A single data point to score.
                                          Must contain an 'id' field.
            ruleset_name (str, optional): The name of the scoring ruleset to use.
            custom_ruleset_path (Union[str, Path], optional): Path to a custom ruleset file.

        Returns:
            dict: A dictionary containing the scores for each parameter and the total score.
                  Column names will match the original input column names if aliases were used.
        """
        if ruleset_name or custom_ruleset_path:
            self.ruleset_definition = _load_ruleset_config(
                ruleset_name, custom_ruleset_path
            )
            self.ruleset_name = ruleset_name or self.ruleset_name
            self.custom_ruleset_path = custom_ruleset_path or self.custom_ruleset_path

        if self.ruleset_definition is None:
            raise ValueError(
                "No ruleset definition provided. Please specify a ruleset name or custom path to a user-defined ruleset."
            )

        validated_df = validate_input_data(
            row,
            self.ruleset_name,
            self.ruleset_definition,
            self.strict,
            self.aliases,
            self.suppress_warnings,
        )
        validated_data = {
            k: v[0] for k, v in validated_df.to_dict(as_series=False).items()
        }

        patient_id = validated_data.get("id", None)

        # Imputation using stored state
        if self.imputation_strategy == "forward":
            if patient_id is None:
                raise ValueError(
                    "Input data must contain an identifier field for continuous scoring."
                )
            patient_last_values = self.last_valid_values.get(patient_id, {})
            for col, value in validated_data.items():
                if pd.isna(value) or value is None:
                    validated_data[col] = patient_last_values.get(col)

            # Update state with the new (potentially imputed) values for the next call
            if patient_id not in self.last_valid_values:
                self.last_valid_values[patient_id] = {}
            for col, value in validated_data.items():
                if not (pd.isna(value) or value is None):
                    self.last_valid_values[patient_id][col] = value
        elif self.imputation_strategy is not None:
            raise ValueError(
                f"Unsupported imputation strategy for continuous scoring: '{self.imputation_strategy}'. "
                f"Only 'forward' is supported."
            )

        # Score the row
        scores = {}
        if "id" in validated_data:
            scores["id"] = patient_id
        if "clock" in validated_data:
            scores["clock"] = validated_data.get("clock", None)

        total_score = 0
        for col, value in validated_data.items():
            if col in self.ruleset_definition:
                score = _get_parameter_score(value, self.ruleset_definition[col])
                if self.score_gap_strategy is not None:
                    if pd.isna(score):
                        if self.score_gap_strategy == "assume-normal":
                            score = 0
                        elif self.score_gap_strategy == "assume-worst":
                            score = self.ruleset_definition[col].get("max_score", 0)
                        else:
                            raise ValueError(
                                f"Unsupported score gap strategy: '{self.score_gap_strategy}'. "
                                f"Supported strategies are 'assume-normal' and 'assume-worst'."
                            )
                scores[col] = score  # Use expected name as key
                if not pd.isna(score):
                    total_score += score
                
                if self.add_directionality:
                    z_min, z_max = _get_zero_range_bounds(self.ruleset_definition[col])
                    direction = _get_parameter_direction(value, self.ruleset_definition[col], z_min, z_max)
                    scores[f"{col}_dir"] = direction
                

        scores[f"{self.ruleset_name}_total_score"] = total_score

        # Normalization
        if self.normalize:
            max_possible = 0
            for param_name, param_score in scores.items():
                if "total_score" in param_name or pd.isna(param_score):
                    continue
                if param_name in self.ruleset_definition:
                    max_possible += self.ruleset_definition[param_name].get(
                        "max_score", 0
                    )

            normalized_score = (
                total_score / max_possible if max_possible > 0 else np.nan
            )
            scores[f"{self.ruleset_name}_total_score_normalized"] = normalized_score

        # Rename score keys back to original user-provided names
        reversed_aliases = {v: k for k, v in self.aliases.items()}
        final_scores = {}
        for key, value in scores.items():
            new_key = reversed_aliases.get(key, key)
            final_scores[new_key] = value

        final_scores = _rename_back_aliases(final_scores, self.aliases)

        return final_scores

    def score(
        self,
        df: Union[pl.DataFrame, pd.DataFrame],
        ruleset_name: str = None,
        custom_ruleset_path: Union[str, Path] = None,
        add_directionality: bool = False,
        keep_only_scored_columns: bool = False
    ) -> pl.DataFrame:
        """Apply the chosen ruleset to score a batch of data rows.

        Parameters:
            df (Union[pl.DataFrame, pd.DataFrame]): A DataFrame containing multiple rows of data.
            ruleset_name (str, optional): The name of the scoring ruleset to use.
            custom_ruleset_path (Union[str, Path], optional): Path to a custom ruleset file.

        Returns:
            pl.DataFrame: A DataFrame containing the scores for each row.
        """
        if isinstance(df, pd.DataFrame):
            df = pl.from_pandas(df)
        if not isinstance(df, pl.DataFrame):
            raise ValueError("Input data must be a DataFrame.")

        if ruleset_name:
            self.ruleset_name = ruleset_name
        if custom_ruleset_path:
            self.custom_ruleset_path = custom_ruleset_path
        if add_directionality:
            self.add_directionality = add_directionality
        if keep_only_scored_columns:
            self.keep_only_scored_columns = keep_only_scored_columns

        scored_data = score(
            df=df,
            ruleset_name=self.ruleset_name,
            custom_ruleset_path=self.custom_ruleset_path,
            strict=self.strict,
            aliases=self.aliases,
            imputation_strategy=self.imputation_strategy,
            normalize=self.normalize,
            suppress_warnings=self.suppress_warnings,
            add_directionality=self.add_directionality,
            keep_only_scored_columns=self.keep_only_scored_columns,
            score_gap_strategy=self.score_gap_strategy
        )

        return pl.DataFrame(scored_data)


##########################################
#               EXAMPLE USAGE            #
##########################################

if __name__ == "__main__":
    pl.Config.set_tbl_cols(25)
    # Example usage
    df = pl.DataFrame(
        {
            "name": [11, 11, 12],
            "clock": [0, 1, 2],
            "hr": [115, None, 120],
            "respiratory_rate": [None, 4, 5],
            "temperature": [37.5, None, 38.0],
            "systolic_bp": [None, 90, 80],
            "oxygen_saturation": [None, 95, 92],
            "avpu": [None, "alert", "pain"],
        }
    )
    import earlywarn

    aliases = earlywarn.rulesets.MEWS.get_alias_template()

    # Example of using EWSScorer for continuous scoring
    print("\n--- Continuous Scoring Example ---")
    scorer = EWSScorer(
        ruleset_name="MEWS",
        imputation_strategy=None,
        aliases={"heart_rate": "hr", "id": "name"},
        normalize=True,
        score_gap_strategy="assume-normal",
        add_directionality=True
    )
    patient_data_stream = [
        {
            "id": 11,
            "clock": 0,
            "hr": 115,
            "respiratory_rate": None,
            "temperature": 37.5,
            "systolic_bp": None,
            "oxygen_saturation": None,
            "avpu": None,
        },
        {
            "id": 11,
            "clock": 1,
            "hr": None,
            "respiratory_rate": 4,
            "temperature": None,
            "systolic_bp": 90,
            "oxygen_saturation": 95,
            "avpu": "alert",
        },
        {
            "id": 12,
            "clock": 0,
            "hr": 120,
            "respiratory_rate": 5,
            "temperature": 38.0,
            "systolic_bp": 80,
            "oxygen_saturation": 92,
            "avpu": "pain",
        },
        {
            "id": 11,
            "clock": 2,
            "hr": 120,
            "respiratory_rate": None,
            "temperature": 38.0,
            "systolic_bp": 80,
            "oxygen_saturation": 92,
            "avpu": "pain",
        },
    ]

    scores = []
    for data_point in patient_data_stream:
        scored_point = scorer.score_row(data_point)
        print(f"Input: {data_point}\nScore: {scored_point}\n")
        scores.append(scored_point)

    s = pl.DataFrame(scores)
    print(s)
