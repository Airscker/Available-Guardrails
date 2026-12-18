"""Aggregate DistilRoBERTa model seeds under the frozen real-data protocol."""

from pathlib import Path

from bandit_tool.intent import aggregate_power_frontier as aggregate
from bandit_tool.intent import power_frontier_distilroberta as experiment


ROOT = Path(experiment.OUTPUT_ROOT)


if __name__ == "__main__":
    aggregate.ROOT = ROOT
    aggregate.OUTPUT = ROOT / "aggregate_power_frontier_real.json.gz"
    aggregate.SEED_CSV = ROOT / "seed_level_effects.csv"
    aggregate.run(ROOT)
