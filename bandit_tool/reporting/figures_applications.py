"""Multi-domain safety-gate availability panels (one PNG per domain + a ceiling).

Reads the frozen aggregate and draws, per domain, certified coverage against
reporting granularity for several safety targets tau, plus a cross-domain panel
of the global-gate safety ceiling.  PNG only, no embedded titles (LaTeX carries
the subcaptions), matching the main figure style.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from bandit_tool import paths

HERE = paths.FIGURES
ROOT = paths.ROOT
AGG = paths.RESULTS / "safety_gate" / "aggregate_multidomain_safety_gate.json.gz"

PANEL_SIZE = (2.7, 1.9)
DOMAIN_ORDER = ("toolcall", "moderation", "medical", "recommendation")
DOMAIN_COLOR = {
    "toolcall": "#B64342", "moderation": "#0F4D92",
    "medical": "#2E8B57", "recommendation": "#7A5195",
}
DOMAIN_SHORT = {
    "toolcall": "Tool-call", "moderation": "Moderation",
    "medical": "Medical", "recommendation": "Recommendation",
}
TAU_SHADE = {"0.70": 0.42, "0.80": 0.66, "0.90": 0.92}

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "pdf.fonttype": 42, "font.size": 7, "axes.labelsize": 7,
    "axes.spines.right": False, "axes.spines.top": False,
    "axes.linewidth": 0.7, "xtick.labelsize": 6.4, "ytick.labelsize": 6.4,
    "legend.fontsize": 6.0, "legend.frameon": False,
    "lines.linewidth": 1.25, "lines.markersize": 3.6,
})


def _save(fig, stem):
    fig.savefig(HERE / f"{stem}.png", dpi=400, bbox_inches="tight",
                pad_inches=0.03, metadata={"Software": "matplotlib"})
    plt.close(fig)


def main():
    data = json.load(gzip.open(AGG, "rt"))
    domains = data["domains"]

    # Per-domain: certified coverage vs granularity, one line per safety target.
    for key in DOMAIN_ORDER:
        dom = domains[key]
        fig, ax = plt.subplots(figsize=PANEL_SIZE)
        base = DOMAIN_COLOR[key]
        for tau, frontier in sorted(dom["availability_frontier"].items()):
            js = sorted((int(j) for j in frontier), key=int)
            ys = [frontier[str(j)] for j in js]
            shade = TAU_SHADE.get(tau, 0.7)
            ax.plot(js, ys, marker="o", color=base, alpha=shade,
                    label=rf"$\tau={float(tau):.2f}$")
        ax.set_xscale("log")
        ax.set_xticks(js, labels=[str(j) for j in js])
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("Reporting units $J$")
        ax.set_ylabel("Certified coverage")
        ax.legend(loc="lower left", handlelength=1.3)
        _save(fig, f"fig4_{key}")

    # Cross-domain safety ceiling: global-gate certified coverage vs tau.
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    for key in DOMAIN_ORDER:
        dom = domains[key]
        taus = sorted(dom["availability_frontier"], key=float)
        ys = [dom["availability_frontier"][t]["1"] for t in taus]
        ax.plot([float(t) for t in taus], ys, marker="o",
                color=DOMAIN_COLOR[key], label=DOMAIN_SHORT[key])
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel(r"Target success rate $\tau$")
    ax.set_ylabel("Global-gate certified coverage")
    ax.legend(loc="lower left", handlelength=1.3)
    _save(fig, "fig4_ceiling")
    print("wrote fig4_{toolcall,moderation,medical,recommendation,ceiling}.png")


if __name__ == "__main__":
    main()
