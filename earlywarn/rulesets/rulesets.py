import pprint
import yaml
from pathlib import Path
from typing import Dict, Any
from rich.console import Console
from rich.panel import Panel
import earlywarn

console = Console()


def rich_warning(msg):
    panel = Panel(
        f"[bold green]ℹ️ INFO [/bold green]\n{msg}", border_style="green", title="!"
    )
    console.print(panel)


class Ruleset:
    """A class representing an Early Warning Score ruleset."""

    def __init__(self, name: str, config: Dict[str, Any]):
        self.name = name
        self.config = config

    def __str__(self) -> str:
        """Pretty-print the ruleset configuration."""
        output = [f"Ruleset: {self.name}"]
        output.append(f"Threshold: {self.config.get('threshold', 'Not specified')}")
        output.append(f"Max score: {self.config.get('max', 'Not specified')}")
        output.append("\nParameters:")

        # Print each parameter's scoring ranges
        for param, param_config in self.config.items():
            if param in ("threshold", "max"):
                continue

            output.append(f"\n  {param}:")
            if "max_score" in param_config:
                output.append(f"    Max score: {param_config['max_score']}")

            if "ranges" in param_config:
                output.append("    Ranges:")
                for range_entry in param_config["ranges"]:
                    score = range_entry["score"]
                    if isinstance(range_entry["range"], list):
                        range_str = (
                            f"[{range_entry['range'][0]}, {range_entry['range'][1]}]"
                        )
                    else:
                        range_str = f"{range_entry['range']}"
                    output.append(f"      {range_str} → {score}")

        return "\n".join(output)

    def __repr__(self) -> str:
        return f"<Ruleset '{self.name}', keys: {', '.join(self.config.keys())}>"

    def get_parameters(self) -> Dict[str, Any]:
        """Get the parameters of the ruleset."""
        return [k for k in self.config.keys() if k not in ("threshold", "max")]

    def get_alias_template(self) -> dict:
        """Get a template for aliases based on the ruleset's parameters."""
        internal_fields = ["id", "clock"]
        internal_fields.extend(self.get_parameters())

        msg = f"Ruleset '{self.name}' requires the following fields: {', '.join(internal_fields)}."
        msg += "\nYou can use the following aliases template to map your DataFrame columns to these fields:"

        aliases = {field: "<your_column_name>" for field in internal_fields}
        pretty_aliases = pprint.pformat(
            aliases, indent=4, width=80, compact=False, sort_dicts=False
        )
        msg += "\n\n" + pretty_aliases

        rich_warning(msg)

        return aliases


def get_ruleset(name: str) -> Ruleset:
    """Get a ruleset by name."""
    if name not in ruleset_configs:
        raise ValueError(f"Ruleset '{name}' not found.")

    return Ruleset(name, ruleset_configs[name])


# Load all rulesets from the YAML file
ruleset_path = Path(earlywarn.__file__).parent / "rulesets" / "thresholds.yaml"

with open(ruleset_path, "r") as f:
    ruleset_configs = yaml.safe_load(f)

# Create ruleset objects for each ruleset in the YAML
# These will be available as earlywarn.ruleset.NEWS, earlywarn.ruleset.MEWS, etc.
for name, config in ruleset_configs.items():
    locals()[name] = Ruleset(name, config)

# Make the ruleset names available
__all__ = list(ruleset_configs.keys())
