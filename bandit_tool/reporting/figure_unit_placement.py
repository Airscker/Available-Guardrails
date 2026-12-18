"""Figure: where each constrained planner places the required HWU reporting units.

(a) Mean units per scenario at J = 34 (DeBERTa, five models), scenarios sorted
    by traffic share.  (b) Certified coverage of the allocation-versus-grouping
    decomposition at J = 34, one point per trained model.
Reads only saved development results.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import matplotlib
from bandit_tool import paths
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bandit_tool.intent import power_frontier as base
from bandit_tool.core.traces import load_trace_dataset

DEV = paths.RESULTS / "boundary_development"
OUT = paths.FIGURES
BLUE, ORANGE, AQUA, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "font.family": "DejaVu Sans"})


def load_part_a(arch, units):
    out = []
    for seed in range(5):
        with gzip.open(DEV / f"partA-{arch}-hwu-{seed}-J{units}.json.gz", "rt") as f:
            out.append(json.load(f))
    return out


def panel_units():
    tasks = load_part_a("deberta", 34)
    trace = paths.MODELS / "deberta" / "traces" / "deberta-hwu.model-seed-0.jsonl"
    ds = load_trace_dataset(trace, name="hwu")
    semantic = base._hwu_scenarios(base._trace_class_names(trace))
    pred = ds.predictions[ds.split == "eval"]
    share = {s: float(np.mean([semantic[p] == s for p in pred])) for s in sorted(set(semantic))}
    names = sorted(share, key=lambda s: share[s])
    units = {k: [np.mean([r["counts"][k][s] for t in tasks for r in t["records"]]) for s in names]
             for k in ("support", "direct", "smallest")}
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    x = np.arange(len(names))
    for key, color, marker, label in (("support", ORANGE, "s", "Support balancing"),
                                      ("direct", BLUE, "o", "Availability planner"),
                                      ("smallest", AQUA, "^", "Smallest first")):
        ax.plot(x, units[key], color=color, marker=marker, markersize=8, linewidth=2, label=label,
                markeredgecolor="white", markeredgewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}" for n in names], rotation=60, ha="right", fontsize=10)
    ax.set_ylabel("Mean reporting units")
    ax.set_xlabel("HWU scenario, least to most traffic")
    ax.grid(axis="y", color="#e6e5e1", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=11, loc="upper center", bbox_to_anchor=(0.43, 1.0))
    fig.tight_layout()
    fig.savefig(OUT / "fig_units_a.png", dpi=250)
    plt.close(fig)


def panel_coverage():
    arms = (("support", "Support\nbalancing", ORANGE, "s"),
            ("support_counts_dp_grouping", "Support\ncounts,\nplanner\ngrouping", MUTED, "D"),
            ("direct_counts_support_grouping", "Planner\ncounts,\nsupport\ngrouping", MUTED, "v"),
            ("direct", "Availability\nplanner", BLUE, "o"),
            ("smallest_counts_support_grouping", "Smallest\nfirst", AQUA, "^"))
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    rng = np.random.default_rng(0)
    for offset, arch, label in ((-0.18, "deberta", "DeBERTa"), (0.18, "distilroberta", "DistilRoBERTa")):
        tasks = load_part_a(arch, 34)
        for i, (key, _, color, marker) in enumerate(arms):
            vals = [np.mean([r["results"][key]["bonferroni"]["coverage"] for r in t["records"]]) for t in tasks]
            face = color if arch == "deberta" else "white"
            ax.scatter(np.full(5, i + offset) + rng.uniform(-0.04, 0.04, 5), vals, s=46, marker=marker,
                       facecolor=face, edgecolor=color, linewidth=1.6, zorder=3)
            ax.hlines(np.mean(vals), i + offset - 0.12, i + offset + 0.12, color=INK, linewidth=2, zorder=4)
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels([a[1] for a in arms], fontsize=9.5)
    ax.set_ylabel("Certified coverage at $J=34$")
    ax.set_ylim(0, 0.45)
    ax.grid(axis="y", color="#e6e5e1", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.scatter([], [], marker="o", facecolor=MUTED, edgecolor=MUTED, label="DeBERTa (filled)")
    ax.scatter([], [], marker="o", facecolor="white", edgecolor=MUTED, label="DistilRoBERTa (open)")
    ax.legend(frameon=False, fontsize=10, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_units_b.png", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    panel_units()
    panel_coverage()
    print("wrote", OUT / "fig_units_a.png", OUT / "fig_units_b.png")
