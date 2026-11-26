from decimal import Decimal
from typing import Dict, Any, Union
import yaml
from pathlib import Path
import earlywarn


def _load_ruleset_config(
    ruleset_name: str, 
    ruleset_path: Union[str, Path] = None
) -> Dict[str, Any]:
    """
    Load a ruleset configuration from a YAML file or built-in configuration.

    Parameters:
            ruleset_name (str): The name of the ruleset to load. This is used to lookup the corresponding section
                                                    in the configuration file after converting it to uppercase.
            ruleset_path (str | Path or None): The path to the YAML file containing the ruleset configuration.
                                                    If None, a built-in configuration file is used.
    Returns:
            Dict[str, Any]: The configuration dictionary for the specified ruleset after validation.
    Raises:
            ValueError: If the ruleset file is not found or if the specified built-in ruleset does not exist
                                    in the loaded configuration.
    """
    if ruleset_path is not None:
        # Turn string into Path if needed
        path = (
            Path(ruleset_path) if not isinstance(ruleset_path, Path) else ruleset_path
        )
    else:
        path = Path(earlywarn.__file__).parent / "rulesets" / "thresholds.yaml"

    # 2) If path exists on disk → load user file
    if path.exists():
        with open(path, "r") as f:
            config = yaml.safe_load(f)
        key = str(ruleset_name)
        if key not in config:
            raise ValueError(f"No built-in ruleset named '{ruleset_name}'")
    else:
        raise ValueError(f"Ruleset file '{ruleset_path}' not found.")

    _validate_ruleset_structure(config[ruleset_name])
    return config[ruleset_name]


def _validate_ruleset_structure(cfg: dict) -> None:
    """
    Validates the structure of a ruleset configuration dictionary.

    Parameters:
        cfg (dict): The ruleset configuration to validate.

    Raises:
        ValueError
    """
    if not isinstance(cfg, dict):
        raise ValueError("Ruleset must be a mapping of parameter→definition")

    for param, defn in cfg.items():
        if param not in ("threshold", "max"):
            if not isinstance(defn, dict) or "ranges" not in defn:
                raise ValueError(
                    f"Ruleset entry for '{param}' must be a dict with a 'ranges' key"
                )
            if not isinstance(defn["ranges"], list):
                raise ValueError(f"In '{param}', 'ranges' must be a list")
            for r in defn["ranges"]:
                if "range" not in r or "score" not in r:
                    raise ValueError(
                        f"Each range in '{param}' needs keys 'range' and 'score'"
                    )



def _bound_decimals(bound) -> int:
    """Number of decimal places a range bound is written with (38.4 -> 1, 92 -> 0)."""
    if isinstance(bound, bool) or not isinstance(bound, float):
        return 0
    exponent = Decimal(repr(bound)).as_tuple().exponent
    return max(0, -exponent)


def get_range_decimals(ruleset_col_def: dict) -> Union[int, None]:
    """
    Return the number of decimal places a parameter's ranges are written with.

    This is the largest number of decimals of any numeric range bound, e.g. 1
    for temperature ranges ``[35.1, 36.0], [36.1, 38.0]`` and 2 for
    ``[92.0, 93.99]``. A value rounded to this precision always falls into a
    range instead of the gap between two ranges (e.g. 38.05 between 38.0 and
    38.1).

    Parameters:
        ruleset_col_def (dict): One parameter's definition from a ruleset,
            i.e. a mapping with a ``ranges`` list.

    Returns:
        int or None: Number of decimal places, or None if the parameter has
        no numeric ranges (e.g. AVPU).
    """
    bounds = [
        b
        for r in ruleset_col_def.get("ranges", [])
        if isinstance(r.get("range"), (list, tuple))
        for b in r["range"]
        if isinstance(b, (int, float)) and not isinstance(b, bool)
    ]
    if not bounds:
        return None
    return max(_bound_decimals(b) for b in bounds)
