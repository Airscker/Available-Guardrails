"""Descriptive validity audit respecting the independent planning unit."""
import gzip
import json
from pathlib import Path
import numpy as np
from scipy.stats import beta
from bandit_tool.synthetic import power_frontier as io
from bandit_tool import paths

ROOT = paths.RESULTS / "selection_mechanism"


def analyze():
    conditions = []
    for path in sorted(ROOT.glob("cell-*.json.gz")):
        raw = json.load(gzip.open(path, "rt"))
        for units in (3, 8):
            rows = [r for r in raw["rows"] if r["units"] == units]
            for method in rows[0]["methods"]:
                rates, intervals = [], []
                uniform = method.startswith("uniform")
                for row in rows:
                    indicators = np.asarray(row["methods"][method]["false_certification"])
                    rates.append(float(indicators.mean()))
                    if not uniform:
                        errors, n = int(indicators.sum()), len(indicators)
                        intervals.append([float(beta.ppf(.025, errors, n-errors+1)) if errors else 0.,
                                          float(beta.ppf(.975, errors+1, n-errors)) if errors < n else 1.])
                conditions.append({"cell": raw["cell"], "units": units, "method": method,
                                   "mean_violation_rate": float(np.mean(rates)),
                                   "plan_cluster_se": float(np.std(rates, ddof=1)/np.sqrt(len(rates))),
                                   "plan_rates": rates, "conditional_plan_binomial_intervals": intervals,
                                   "interval_scope": "pointwise conditional on each frozen plan; no simultaneous claim",
                                   "uniform_control": uniform})
    return {"conditions": conditions, "max_condition_mean_violation_rate": max(r["mean_violation_rate"] for r in conditions),
            "method": "Independent plans determine aggregate Monte Carlo uncertainty. Conditional plan intervals use 100 certification draws. Uniform controls use expected fractional outcomes, not binomial counts."}


if __name__ == "__main__":
    output = ROOT / "validity_audit.json.gz"
    if output.exists():
        raise FileExistsError(output)
    result = analyze()
    io._write(output, result)
    print(json.dumps({"conditions": len(result["conditions"]), "max_condition_mean_violation_rate": result["max_condition_mean_violation_rate"]}))
