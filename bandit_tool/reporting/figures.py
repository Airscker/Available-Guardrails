"""Build the paper figures from saved aggregates; output goes to figures/."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from bandit_tool import paths


HERE = paths.FIGURES
ROOT = paths.ROOT
RESULTS = paths.RESULTS
SUPPORT = RESULTS / "granularity_scaling/support_law.json.gz"
DIRECT_SYNTH = (
    RESULTS / "power_frontier_synthetic/aggregate_power_frontier_synthetic.json.gz"
)
HELDOUT_SYNTH = (
    RESULTS / "cross_validated_power_synthetic/aggregate_cross_validated_power_synthetic.json.gz"
)
HELDOUT_REAL = (
    RESULTS / "cross_validated_power_real/aggregate_cross_validated_power_real.json.gz"
)
DEBERTA_REAL = (
    RESULTS / "power_frontier_real/aggregate_power_frontier_real.json.gz"
)
DISTIL_REAL = (
    RESULTS / "power_frontier_real_distilroberta/aggregate_power_frontier_real.json.gz"
)
SHIFT = RESULTS / "controlled_shift/aggregate_controlled_shift.json"

COLORS = {
    "heldout": "#0F4D92",
    "direct": "#B64342",
    "support": "#7884B4",
    "equal": "#A8A8A8",
    "random": "#42949E",
    "oracle": "#2E8B57",
    "banking": "#0F4D92",
    "clinc": "#B64342",
    "hwu": "#2E8B57",
    "stale": "#4D4D4D",
    "matched_recalibration": "#0F4D92",
    "oracle_importance_rejection": "#2E8B57",
    "estimated_importance_rejection": "#B64342",
}

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "svg.fonttype": "none",
    "svg.hashsalt": "decider-iclr2027-revision",
    "pdf.fonttype": 42,
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7.5,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.7,
    "xtick.labelsize": 6.4,
    "ytick.labelsize": 6.4,
    "legend.fontsize": 6.2,
    "legend.frameon": False,
    "lines.linewidth": 1.25,
    "lines.markersize": 3.8,
})


def read(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(path.read_text())


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_rows(path, fields, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


PANEL_SIZE = (2.85, 1.62)


def save_png(fig, stem):
    """Write one subplot panel as a standalone PNG (no embedded title/label)."""
    png = HERE / f"{stem}.png"
    fig.savefig(png, dpi=400, bbox_inches="tight", pad_inches=0.03,
                metadata={"Software": "matplotlib"})
    plt.close(fig)


def figure_synthetic():
    support = read(SUPPORT)
    direct = read(DIRECT_SYNTH)
    heldout = read(HELDOUT_SYNTH)
    required = [
        row for row in support["required_support"]
        if row["tau"] == .9 and row["delta"] == .05
        and row["target_availability"] == .8
    ]
    source = []
    for row in required:
        source.append({
            "panel": "a", "series": f"error_ratio_{row['true_error_ratio']}",
            "category": row["units"], "mean": row["required_selected_support"],
            "low": "", "high": "", "n": "analytic",
        })

    score_order = ("oracle", "strong", "weak", "uninformative")
    score_labels = ("Oracle", "Strong", "Weak", "Uninform.")
    for score in score_order:
        summary = heldout["factor_strata"]["score"][score]["difference_distribution"]
        source.append({
            "panel": "b", "series": "heldout-minus-support",
            "category": score, "mean": summary["mean"],
            "low": summary["quantile_05"], "high": summary["quantile_95"],
            "n": summary["n"],
        })

    regret_names = (
        "support_balanced", "equal_count", "power_plugin",
        "power_cross_validated", "random_grouping",
    )
    for name in regret_names:
        summary = heldout["absolute_oracle_regret"][name]
        source.append({
            "panel": "c", "series": name, "category": "mean",
            "mean": summary["mean"], "low": summary["median"],
            "high": "", "n": summary["n"],
        })

    comparison = "power_plugin-minus-support_balanced"
    for count in (10, 50, 100, 500):
        direct_summary = direct["factor_strata"][comparison]["K"][str(count)][
            "difference_distribution"
        ]
        heldout_summary = heldout["factor_strata"]["K"][str(count)][
            "difference_distribution"
        ]
        for name, summary in (("direct", direct_summary), ("heldout", heldout_summary)):
            source.append({
                "panel": "d", "series": name, "category": count,
                "mean": summary["mean"], "low": summary["quantile_05"],
                "high": summary["quantile_95"], "n": summary["n"],
            })
    write_rows(
        HERE / "fig1_support_frontier_source.csv",
        ("panel", "series", "category", "mean", "low", "high", "n"),
        source,
    )

    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    ratios = sorted({row["true_error_ratio"] for row in required})
    palette = plt.cm.Blues(np.linspace(.35, .95, len(ratios)))
    for ratio, color in zip(ratios, palette):
        rows = sorted(
            [row for row in required if row["true_error_ratio"] == ratio],
            key=lambda row: row["units"],
        )
        ax.plot([r["units"] for r in rows],
                [r["required_selected_support"] for r in rows],
                marker="o", color=color, label=f"{ratio:.2g}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([1, 5, 50, 500], labels=["1", "5", "50", "500"])
    ax.set_xlabel("Simultaneous units $J$")
    ax.set_ylabel("Support for 80% availability")
    ax.legend(title=r"$r/(1-\tau)$", title_fontsize=6.2, ncol=5,
              loc="lower center", bbox_to_anchor=(0.5, 1.02),
              handlelength=1.0, columnspacing=.6, handletextpad=0.4)
    save_png(fig, "fig1_a")

    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    summaries = [heldout["factor_strata"]["score"][key]["difference_distribution"]
                 for key in score_order]
    means = np.asarray([row["mean"] for row in summaries])
    lows = np.asarray([row["quantile_05"] for row in summaries])
    highs = np.asarray([row["quantile_95"] for row in summaries])
    y = np.arange(len(score_order))
    ax.errorbar(means, y, xerr=[means - lows, highs - means], fmt="o",
                color=COLORS["heldout"], capsize=2, lw=1)
    ax.axvline(0, color="#767676", lw=.8)
    ax.set_yticks(y, score_labels)
    ax.invert_yaxis()
    ax.set_xlabel("Coverage effect vs support-balanced")
    save_png(fig, "fig1_b")

    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    labels = ("Support-balanced", "Equal-count", "Direct plug-in",
              "Held-out", "Random-order")
    colors = (COLORS["support"], COLORS["equal"], COLORS["direct"],
              COLORS["heldout"], COLORS["random"])
    means = [heldout["absolute_oracle_regret"][key]["mean"] for key in regret_names]
    medians = [heldout["absolute_oracle_regret"][key]["median"] for key in regret_names]
    x = np.arange(len(labels))
    ax.bar(x, means, color=colors, width=.68, edgecolor="white", linewidth=.5)
    ax.scatter(x, medians, marker="_", s=95, color="#272727", zorder=3,
               label="median")
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_ylabel("Coverage gap to oracle")
    ax.legend(loc="upper right")
    save_png(fig, "fig1_c")

    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    class_counts = (10, 50, 100, 500)
    direct_means = [direct["factor_strata"][comparison]["K"][str(k)][
        "difference_distribution"]["mean"] for k in class_counts]
    heldout_means = [heldout["factor_strata"]["K"][str(k)][
        "difference_distribution"]["mean"] for k in class_counts]
    positions = np.arange(len(class_counts))
    width = .34
    ax.bar(positions - width / 2, direct_means, width, color=COLORS["direct"],
           label="Direct plug-in")
    ax.bar(positions + width / 2, heldout_means, width, color=COLORS["heldout"],
           label="Held-out selection")
    ax.axhline(0, color="#767676", lw=.8)
    ax.set_xticks(positions, [str(k) for k in class_counts])
    ax.set_xlabel("Class count $K$")
    ax.set_ylabel("Mean effect vs support-balanced")
    ax.legend(loc="upper left")
    save_png(fig, "fig1_d")


def figure_real():
    aggregate = read(HELDOUT_REAL)
    direct = {"deberta": read(DEBERTA_REAL), "distilroberta": read(DISTIL_REAL)}
    datasets = ("banking", "clinc", "hwu")
    dataset_labels = {"banking": "BANKING", "clinc": "CLINC", "hwu": "HWU"}
    method_styles = {
        "power_cross_validated": ("Held-out planner", "-", "o", COLORS["heldout"]),
        "support_balanced": ("Support-balanced", "--", "s", COLORS["support"]),
        "random_grouping": ("Random-order", ":", "^", COLORS["random"]),
    }
    source = []
    for architecture in ("deberta", "distilroberta"):
        for dataset in datasets:
            analyses = aggregate["datasets"][architecture][dataset]["analyses"]
            group_count = {"banking": 77, "clinc": 150, "hwu": 60}[dataset]
            units_grid = tuple(sorted({u for u in (1, 2, 3, 5, 8, 13, 21, 34, group_count)
                                       if u <= group_count}))
            for units in units_grid:
                entry = analyses[f"qhat:{units}:iid_eval_mixture:coverage"]
                for method in method_styles:
                    summary = entry["methods"][method]
                    source.append({
                        "panel": "a" if architecture == "deberta" else "b",
                        "architecture": architecture, "dataset": dataset,
                        "requested_units": units, "series": method,
                        "model_seed": "mean", "value": summary["mean"],
                    })
            for units in (13, 21):
                entry = analyses[f"qhat:{units}:iid_eval_mixture:coverage"]
                values = entry["paired"][
                    "power_cross_validated-minus-support_balanced"
                ]["values"]
                for seed, value in enumerate(values):
                    source.append({
                        "panel": "c", "architecture": architecture,
                        "dataset": dataset, "requested_units": units,
                        "series": "heldout-minus-support", "model_seed": seed,
                        "value": value,
                    })
    for architecture, payload in direct.items():
        arch_key = next(iter(payload["datasets"]))
        semantic = payload["datasets"][arch_key]["hwu"]["analyses"][
            "hierarchy_constrained_minus_unconstrained_coverage"
        ]
        for units in (21, 34):
            values = semantic[f"qhat:{units}:iid_eval_mixture"]["values"]
            for seed, value in enumerate(values):
                source.append({
                    "panel": "d", "architecture": architecture,
                    "dataset": "hwu", "requested_units": units,
                    "series": "hierarchy-minus-unconstrained",
                    "model_seed": seed, "value": value,
                })
    write_rows(
        HERE / "fig2_independent_models_source.csv",
        ("panel", "architecture", "dataset", "requested_units", "series",
         "model_seed", "value"), source,
    )

    for architecture, stem in (("deberta", "fig2_a"), ("distilroberta", "fig2_b")):
        fig, ax = plt.subplots(figsize=PANEL_SIZE)
        for dataset in datasets:
            analyses = aggregate["datasets"][architecture][dataset]["analyses"]
            units = sorted({
                int(key.split(":")[1]) for key in analyses
                if key.startswith("qhat:") and key.endswith("iid_eval_mixture:coverage")
            })
            for method, (_, linestyle, marker, _) in method_styles.items():
                values = [analyses[f"qhat:{u}:iid_eval_mixture:coverage"][
                    "methods"][method]["mean"] for u in units]
                ax.plot(units, values, linestyle=linestyle, marker=marker,
                        color=COLORS[dataset], alpha=1 if method == "power_cross_validated" else .63)
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 13, 34, 100], labels=["1", "5", "13", "34", "100"])
        ax.set_ylim(-.02, 1.02)
        ax.set_xlabel("Requested units $J$")
        ax.set_ylabel("IID certified coverage")
        if architecture == "deberta":
            ax.legend(handles=[
                Line2D([], [], color=COLORS[key], label=dataset_labels[key]) for key in datasets
            ], ncol=1, loc="upper right", handlelength=1.5)
        else:
            ax.legend(handles=[
                Line2D([], [], color="#4D4D4D", ls=style[1], marker=style[2], label=style[0])
                for style in method_styles.values()
            ], ncol=1, loc="upper right", handlelength=1.5)
        save_png(fig, stem)

    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    categories = [(arch, ds) for arch in ("deberta", "distilroberta") for ds in datasets]
    positions = np.arange(len(categories))
    for pos, (architecture, dataset) in enumerate(categories):
        analyses = aggregate["datasets"][architecture][dataset]["analyses"]
        for offset, units, marker in ((-.12, 13, "o"), (.12, 21, "s")):
            values = analyses[f"qhat:{units}:iid_eval_mixture:coverage"][
                "paired"]["power_cross_validated-minus-support_balanced"]["values"]
            jitter = np.linspace(-.035, .035, len(values))
            ax.scatter(pos + offset + jitter, values, s=13, marker=marker,
                       color=COLORS[dataset], alpha=.82, edgecolors="white", linewidths=.25)
            ax.plot([pos + offset - .07, pos + offset + .07], [np.mean(values)] * 2,
                    color="#272727", lw=1.2)
    ax.axhline(0, color="#767676", lw=.8)
    short_arch = {"deberta": "DeB", "distilroberta": "Distil"}
    ax.set_xticks(positions, [f"{short_arch[a]}\n{dataset_labels[d]}" for a, d in categories])
    ax.set_ylabel("Held-out minus support-balanced")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color="#4D4D4D", label="$J=13$"),
                       Line2D([], [], marker="s", ls="", color="#4D4D4D", label="$J=21$")],
              ncol=2, loc="upper right")
    save_png(fig, "fig2_c")

    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    positions = np.arange(4)
    labels = ("DeB\n$J=21$", "DeB\n$J=34$", "Distil\n$J=21$", "Distil\n$J=34$")
    items = []
    for architecture, payload in direct.items():
        arch_key = next(iter(payload["datasets"]))
        semantic = payload["datasets"][arch_key]["hwu"]["analyses"][
            "hierarchy_constrained_minus_unconstrained_coverage"
        ]
        for units in (21, 34):
            items.append(semantic[f"qhat:{units}:iid_eval_mixture"]["values"])
    for pos, values in zip(positions, items):
        ax.scatter(np.full(5, pos) + np.linspace(-.06, .06, 5), values, s=14,
                   color=COLORS["hwu"], alpha=.82)
        ax.plot([pos - .11, pos + .11], [np.mean(values)] * 2,
                color="#272727", lw=1.3)
    ax.axhline(0, color="#767676", lw=.8)
    ax.set_xticks(positions, labels)
    ax.set_ylabel("Hierarchy minus unconstrained")
    save_png(fig, "fig2_d")


def interval(summary):
    low, high = summary["hierarchical_bootstrap_95_interval"]
    return summary["mean_of_model_means"], low, high


def shift_summary(payload, scenario, method, metric):
    summary = payload["scenarios"][scenario]["methods"][method][metric]
    return (np.nan, np.nan, np.nan) if summary is None else interval(summary)


def figure_shift():
    payload = read(SHIFT)
    methods = (
        "stale", "matched_recalibration", "oracle_importance_rejection",
        "estimated_importance_rejection",
    )
    names = {
        "stale": "Stale", "matched_recalibration": "Matched labels",
        "oracle_importance_rejection": "Oracle weights",
        "estimated_importance_rejection": "Estimated weights",
    }
    prior = [f"label_prior_p{x:.4f}" for x in (0, .05, .10, .15, .20, .25, .30)]
    conditional = ("baseline", "conditional_s0.025", "conditional_s0.050", "conditional_s0.100")
    source = []
    for scenario in prior:
        magnitude = payload["scenarios"][scenario]["scenario"]["oos_prevalence"]
        for method in methods:
            for metric in ("realized_precision", "coverage"):
                mean, low, high = shift_summary(payload, scenario, method, metric)
                source.append({"panel": "a" if metric == "realized_precision" else "b",
                               "scenario": scenario, "magnitude": magnitude,
                               "method": method, "metric": metric, "mean": mean,
                               "low": low, "high": high})
    for scenario in conditional:
        magnitude = payload["scenarios"][scenario]["scenario"]["severity"]
        for method in ("stale", "matched_recalibration"):
            for metric in ("realized_precision", "coverage"):
                mean, low, high = shift_summary(payload, scenario, method, metric)
                source.append({"panel": "c", "scenario": scenario,
                               "magnitude": magnitude, "method": method,
                               "metric": metric, "mean": mean, "low": low, "high": high})
    detection = ("baseline", "label_prior_p0.1000", "label_prior_p0.2000",
                 "label_prior_p0.3000", "conditional_s0.025", "conditional_s0.050",
                 "conditional_s0.100")
    for scenario in detection:
        spec = payload["scenarios"][scenario]["scenario"]
        mean, low, high = interval(payload["scenarios"][scenario]["monitor"]["detected_by_2000"])
        source.append({"panel": "d", "scenario": scenario,
                       "magnitude": spec["severity"] if spec["shift_type"] == "conditional_error" else spec["oos_prevalence"],
                       "method": "monitor", "metric": "detected_by_2000",
                       "mean": mean, "low": low, "high": high})
    write_rows(HERE / "fig3_shift_boundary_source.csv",
               ("panel", "scenario", "magnitude", "method", "metric", "mean", "low", "high"), source)

    prevalence = 100 * np.asarray((0, .05, .10, .15, .20, .25, .30))
    for metric, stem, ylabel in (("realized_precision", "fig3_a", "Realized precision"),
                                 ("coverage", "fig3_b", "Certified coverage")):
        fig, ax = plt.subplots(figsize=PANEL_SIZE)
        for method in methods:
            values = [shift_summary(payload, scenario, method, metric) for scenario in prior]
            means = np.asarray([v[0] for v in values]); lows = np.asarray([v[1] for v in values]); highs = np.asarray([v[2] for v in values])
            ax.plot(prevalence, means, marker="o", color=COLORS[method], label=names[method])
            ax.fill_between(prevalence, lows, highs, color=COLORS[method], alpha=.1, linewidth=0)
        if metric == "realized_precision":
            ax.axhline(.9, color="#767676", ls="--", lw=.8)
        else:
            ax.legend(ncol=2, loc="lower left", columnspacing=.7)
        ax.set_xlabel("Deployment OOS prevalence (%)")
        ax.set_ylabel(ylabel)
        save_png(fig, stem)

    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    severity = 100 * np.asarray((0, .025, .05, .10))
    for method in ("stale", "matched_recalibration"):
        for metric, ls, marker in (("realized_precision", "-", "o"), ("coverage", "--", "s")):
            means = [shift_summary(payload, scenario, method, metric)[0] for scenario in conditional]
            ax.plot(severity, means, color=COLORS[method], ls=ls, marker=marker,
                    label=f"{names[method]}: {'precision' if metric == 'realized_precision' else 'coverage'}")
    ax.axhline(.9, color="#767676", ls=":", lw=.8)
    ax.set_xlabel("Conditional-error severity (%)"); ax.set_ylabel("Metric value")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, -.28), columnspacing=.7)
    save_png(fig, "fig3_c")

    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    labels = ("None", "OOS\n10%", "OOS\n20%", "OOS\n30%", "Cond.\n2.5%", "Cond.\n5%", "Cond.\n10%")
    values = [interval(payload["scenarios"][scenario]["monitor"]["detected_by_2000"]) for scenario in detection]
    means = np.asarray([v[0] for v in values]); lows = np.asarray([v[1] for v in values]); highs = np.asarray([v[2] for v in values])
    x = np.arange(len(labels))
    ax.errorbar(x, means, yerr=[means-lows, highs-means], fmt="none", ecolor="#4D4D4D", capsize=2)
    ax.scatter(x, means, c=["#767676"] + [COLORS["oracle"]] * 3 + [COLORS["direct"]] * 3, s=22)
    ax.set_xticks(x, labels); ax.set_ylim(-.04, 1.08)
    ax.set_ylabel("Detected within 2,000 labels")
    save_png(fig, "fig3_d")


def main():
    multidomain_agg = (
        RESULTS / "safety_gate/"
        "aggregate_multidomain_safety_gate.json.gz"
    )
    inputs = (SUPPORT, DIRECT_SYNTH, HELDOUT_SYNTH, HELDOUT_REAL,
              DEBERTA_REAL, DISTIL_REAL, SHIFT, multidomain_agg)
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(path)
    HERE.mkdir(parents=True, exist_ok=True)
    for stale in HERE.glob("fig*"):
        if stale.suffix in {".png", ".pdf", ".svg"}:
            stale.unlink()
    figure_synthetic()
    figure_real()
    figure_shift()
    from bandit_tool.reporting import figures_applications
    figures_applications.main()
    outputs = sorted(path for path in HERE.iterdir()
                     if path.name.startswith("fig") and path.suffix in {".png", ".csv"})
    manifest = {
        "schema_version": 2,
        "backend": "python_matplotlib",
        "source_script_sha256": sha256(Path(__file__)),
        "inputs": {str(path.relative_to(ROOT)): sha256(path) for path in inputs},
        "outputs": {path.name: sha256(path) for path in outputs},
        "data_integrity": {
            "synthetic_direct_cells": 222,
            "synthetic_heldout_cells": 215,
            "real_architectures": 2,
            "real_models_per_architecture_dataset": 5,
            "nested_resplits_per_model": 30,
            "excluded_observations": 0,
        },
    }
    (HERE / "figure_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(f"wrote {len(outputs)} figure/source files and figure_manifest.json")


if __name__ == "__main__":
    main()
