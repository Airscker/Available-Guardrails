"""Generate the paper's LaTeX tables for the boundary studies from saved summaries.

Every number in these tables is read from a machine-readable summary; nothing
is transcribed by hand.  Output: figures/generated_tables.tex.
"""
from __future__ import annotations

import json
from pathlib import Path
from bandit_tool import paths

DEV = paths.RESULTS / "boundary_development" / "summary.json"
PRO = paths.RESULTS / "boundary_confirmation" / "summary.json"
SYN = paths.RESULTS / "budget_matched" / "aggregate.json"
OUT = paths.FIGURES / "generated_tables.tex"

ARCH = {"deberta": "DeBERTa", "distilroberta": "DistilRoBERTa", "resnet18": "ResNet-18"}
ARMS = {
    "support": "Support balancing",
    "smallest_first": "Smallest first",
    "direct": "Availability planner",
    "direct_predictive": "Availability planner, predictive",
    "support_budget": "Level allocation, plug-in",
    "support_budget_predictive": "Level allocation, predictive",
    "direct_then_budget": "Planner then levels, plug-in",
    "direct_then_budget_predictive": "Planner then levels, predictive",
    "joint": "Joint planner, plug-in",
    "joint_predictive": "Joint planner, predictive",
    "direct_scenario_balanced": "Scenario-balanced planner",
}


def fmt(x, signed=False, d=3):
    s = f"{x:+.{d}f}" if signed else f"{x:.{d}f}"
    return s.replace("-", "$-$")


def cells_header(rows):
    return " & ".join(f"{ARCH[r['architecture']]} $J={r['units']}$" for r in rows)


def table(caption, label, header, body, cols):
    return ("\\begin{table}[t]\n\\centering\\small\n\\caption{" + caption + "}\n\\label{" + label + "}\n"
            "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{@{}l" + "c" * cols + "@{}}\n\\toprule\n"
            + header + "\\\\\n\\midrule\n" + body + "\\bottomrule\n\\end{tabular}}\n\\end{table}\n")


def decomposition(dev):
    A = dev["part_a"]
    keys = [("support", "Support counts, support grouping"),
            ("support_counts_dp_grouping", "Support counts, planner grouping"),
            ("direct_counts_support_grouping", "Planner counts, support grouping"),
            ("direct", "Planner counts, planner grouping"),
            ("smallest_counts_support_grouping", "Smallest-first counts, support grouping"),
            ("smallest_counts_dp_grouping", "Smallest-first counts, planner grouping"),
            ("heldout_all", "Held-out selection, full pool"),
            ("heldout_random5", "Held-out selection, random maps")]
    rows = A["coverage"]["support"]
    body = ""
    for k, name in keys:
        body += name + " & " + " & ".join(f"{fmt(r['mean'])} [{fmt(r['min'])}, {fmt(r['max'])}]"
                                          for r in A["coverage"][k]) + "\\\\\n"
    body += "\\midrule\nSingle-intent traffic, support & " + " & ".join(
        fmt(r["mean"]) for r in A["singleton_traffic"]["support"]) + "\\\\\n"
    body += "Single-intent traffic, planner & " + " & ".join(
        fmt(r["mean"]) for r in A["singleton_traffic"]["direct"]) + "\\\\\n"
    body += "Single-intent traffic, smallest first & " + " & ".join(
        fmt(r["mean"]) for r in A["singleton_traffic"]["smallest_counts_support_grouping"]) + "\\\\\n"
    return table("HWU development replay of the published scenario-preserving candidates: certified coverage, "
                 "mean over five trained models with the model range in brackets, and the share of deployment "
                 "traffic that falls in single-intent units.", "tab:hwu-decomposition",
                 "Units per scenario, grouping & " + cells_header(rows), body, len(rows))


def protocol_table(B, caption, label, arms=None):
    m = B["crossfit"]
    arms = arms or list(ARMS)
    rows = m["coverage"]["support"]
    body = ""
    for a in arms:
        if a not in m["coverage"]:
            continue
        body += ARMS[a] + " & " + " & ".join(fmt(r["mean"]) for r in m["coverage"][a]) + "\\\\\n"
    body += "\\midrule\n"
    for a in ("support", "smallest_first", "direct", "joint_predictive"):
        body += "Groups served, " + ARMS[a].lower() + " & " + " & ".join(
            f"{r['mean']:.2f}" for r in m["scenario"][a]["served"]) + "\\\\\n"
    for a in ("support", "joint_predictive"):
        body += "Balanced coverage, " + ARMS[a].lower() + " & " + " & ".join(
            fmt(r["mean"]) for r in m["scenario"][a]["balanced"]) + "\\\\\n"
    body += "Zero-level units, joint predictive & " + " & ".join(
        f"{r['mean']:.1f}" for r in m["calibration"]["joint_predictive"]["abandoned_units"]) + "\\\\\n"
    return table(caption, label, "Design & " + cells_header(rows), body, len(rows))


def hypotheses_table(pro):
    out = ""
    hyp = [("H1 direct minus support", "H1 planner $-$ support"),
           ("H2 smallest_first minus support", "H2 smallest first $-$ support"),
           ("H3 support_budget_predictive minus support", "H3 level allocation $-$ support"),
           ("H4 joint_predictive minus support", "H4 joint $-$ support"),
           ("H5 joint_predictive minus direct_predictive", "H5 joint $-$ planner (predictive)"),
           ("descriptive joint_predictive minus smallest_first", "Joint $-$ smallest first")]
    for ds, d in pro["datasets"].items():
        rows = d["hypotheses"][hyp[0][0]]
        body = ""
        for key, name in hyp:
            body += name + " & " + " & ".join(
                ("\\textbf{" if c["supported"] and not key.startswith("descriptive") else "{")
                + f"{fmt(c['mean'], True)}" + "}" + f" [{fmt(c['min'], True)}, {fmt(c['max'], True)}] ({c['positive']})"
                for c in d["hypotheses"][key]) + "\\\\\n"
        body += "\\midrule\n\\multicolumn{" + str(len(rows) + 1) + "}{@{}l}{\\emph{Secondary: in-sample planning statistics}}\\\\\n"
        for key, name in hyp[:5]:
            body += name + " & " + " & ".join(
                f"{fmt(c['mean'], True)} ({c['positive']})" for c in d["secondary_in_sample"][key]) + "\\\\\n"
        name = {"clinc": "CLINC150 with ten domains", "cifar100": "CIFAR-100 with twenty superclasses"}[ds]
        out += table(f"Preregistered confirmation on {name}: model-level effects on certified coverage (mean, "
                     "model range, and number of positive models out of five). Bold entries meet the frozen "
                     "support criterion.", f"tab:prospective-{ds}", "Comparison & " + cells_header(rows), body,
                     len(rows))
        out += protocol_table(d["part_b"], f"Preregistered confirmation on {name}: mean certified coverage of every "
                              "arm under cross-fitted planning, groups with at least one certified unit, "
                              "scenario-balanced coverage, and the number of units given zero level.",
                              f"tab:prospective-arms-{ds}")
    dec = pro["decision"]
    names = {"H1 direct minus support": "H1: availability planner vs. support balancing",
             "H2 smallest_first minus support": "H2: smallest-first rule vs. support balancing",
             "H3 support_budget_predictive minus support": "H3: level allocation only vs. support balancing",
             "H4 joint_predictive minus support": "H4: joint planner vs. support balancing",
             "H5 joint_predictive minus direct_predictive": "H5: joint planner vs. equal-level planner",
             "descriptive joint_predictive minus smallest_first": "Joint planner vs. smallest-first rule"}
    body = "".join(f"{names[k]} & {v['supported_cells']} of {v['cells']} & {v['verdict']}\\\\\n"
                   for k, v in dec.items())
    out += table("Frozen decision rule applied to all confirmation cells.", "tab:prospective-decision",
                 "Hypothesis & Supported cells & Verdict", body, 2)
    return out


def procedures_table(dev, pro):
    A = dev["part_a"]["procedures"]
    rows = A["bonferroni"]["support"]
    body = ""
    for proc, name in (("bonferroni", "Bonferroni fixed sequence"), ("sidak", "Sidak fixed sequence"),
                       ("graph", "Graphical recycling"), ("holm_start", "Weighted Holm, planned start only")):
        for arm, an in (("support", "support"), ("direct", "planner"), ("smallest_counts_support_grouping", "smallest first")):
            body += f"{name}, {an} & " + " & ".join(fmt(r["mean"]) for r in A[proc][arm]) + "\\\\\n"
        body += f"{name}, planner $-$ support & " + " & ".join(fmt(r["mean"], True) for r in A[proc]["direct minus support"]) + "\\\\\n"
        body += "\\midrule\n" if proc != "holm_start" else ""
    out = table("Certified coverage on the HWU development replay under four valid familywise procedures "
                "(mean over five models).", "tab:procedures-hwu", "Procedure, design & " + cells_header(rows),
                body.replace("Sidak", "{\\v{S}}id{\\'a}k"), len(rows))
    for ds, d in pro["datasets"].items():
        rows = d["hypotheses"]["H1 direct minus support"]
        body = ""
        for h, hn in (("H1 direct minus support", "planner $-$ support"),
                      ("H2 smallest_first minus support", "smallest first $-$ support"),
                      ("H4 joint_predictive minus support", "joint $-$ support")):
            body += f"Bonferroni, {hn} & " + " & ".join(fmt(c["mean"], True) for c in d["hypotheses"][h]) + "\\\\\n"
            for proc, pn in (("sidak", "{\\v{S}}id{\\'a}k"), ("graph", "Graphical"), ("holm_start", "Holm start")):
                body += f"{pn}, {hn} & " + " & ".join(
                    fmt(c["mean"], True) for c in d["secondary_procedures"][f"{h} [{proc}]"]) + "\\\\\n"
        name = {"clinc": "CLINC150", "cifar100": "CIFAR-100"}[ds]
        out += table(f"Confirmation effects on {name} under the four procedures (mean over five models).",
                     f"tab:procedures-{ds}", "Procedure, comparison & " + cells_header(rows), body, len(rows))
    return out


def uncertainty_table(dev, pro):
    sources = [("HWU (development)", dev["part_b"])] + [
        ({"clinc": "CLINC150", "cifar100": "CIFAR-100"}[k], v["part_b"]) for k, v in pro["datasets"].items()]
    out = ""
    for name, B in sources:
        fc = B["heldout_forecast"]
        rows = fc["support"]["forecast_minus_realized"]
        body = ""
        for arm in ("support", "smallest_first", "direct_predictive", "joint_predictive"):
            body += f"{ARMS[arm]}: held-out bias & " + " & ".join(fmt(r["mean"], True) for r in fc[arm]["forecast_minus_realized"]) + "\\\\\n"
            body += f"{ARMS[arm]}: in-sample bias & " + " & ".join(fmt(r["mean"], True) for r in fc[arm]["in_sample_minus_realized"]) + "\\\\\n"
            body += f"{ARMS[arm]}: 5\\% bound holds & " + " & ".join(f"{r['mean']:.2f}" for r in fc[arm]["lower05_covers"]) + "\\\\\n"
            body += f"{ARMS[arm]}: 10\\% bound holds & " + " & ".join(f"{r['mean']:.2f}" for r in fc[arm]["lower10_covers"]) + "\\\\\n"
        out += table(f"Forecasting realized starting coverage on {name}. Plans are built on half of the planning "
                     "labels and forecast on the other half with posterior-predictive availability; bias is the mean "
                     "forecast minus realized coverage, and the bound rows give how often realized coverage is at "
                     "least the forecast's lower 5\\% or 10\\% quantile (nominal 0.95 and 0.90).",
                     "tab:forecast-" + name.split()[0].lower().replace("-", ""), "Design and quantity & " + cells_header(rows),
                     body, len(rows))
    return out


def synthetic_table(syn):
    s = syn["summary"]
    body = ""
    for frac, fname in (("1.0", "Equal to certification"), ("0.25", "20\\% of all labels")):
        for rule in ("jeffreys", "predictive"):
            cells = []
            for proc in ("bonferroni", "sidak", "holm"):
                v = s[f"alloc|{frac}|{rule}|{proc} minus equal"]
                cells.append(f"{fmt(v['mean'], True)} ({v['frac_positive']:.2f})")
            body += f"{fname}, {'plug-in' if rule == 'jeffreys' else 'predictive'} & " + " & ".join(cells) + "\\\\\n"
    body += "\\midrule\nEqual-level coverage & " + " & ".join(
        fmt(s[f"equal|{p}"]["mean_coverage"]) for p in ("bonferroni", "sidak", "holm")) + "\\\\\n"
    va = syn["validity_audit"]
    body += "Unsafe-unit audit: max false-certification rate & " + " & ".join(
        fmt(va[p]["max"]) for p in ("bonferroni", "sidak", "holm")) + "\\\\\n"
    return table("Synthetic level allocation under matched label budgets: mean coverage gain over the equal split "
                 "(fraction of truths with a positive gain in parentheses) across 2{,}880 truths, for two planning "
                 "sample sizes, two availability rules, and three certification procedures. The audit injects "
                 "unsafe units; the nominal familywise level is 0.10.", "tab:budget-matched",
                 "Planning sample, rule & Bonferroni & {\\v{S}}id{\\'a}k & Weighted Holm", body, 3)


SMALL = paths.RESULTS / "small_groups" / "summary.json"


def small_groups_table():
    if not SMALL.exists():
        return ""
    s = json.loads(SMALL.read_text())
    names = {"hwu": "HWU", "clinc": "CLINC150", "cifar100": "CIFAR-100"}
    keys = sorted(s, key=lambda k: ("hwu clinc cifar100".split().index(k.split("|")[0]), k))
    header = "Groups, design & " + " & ".join(
        f"{names[k.split('|')[0]]} {ARCH[k.split('|')[1]]} ${k.split('|')[2][0]}={k.split('|')[2][1:]}$" for k in keys)
    body = ""
    for third, tn in (("smallest_third", "Smallest third"), ("largest_third", "Largest third")):
        for arm in ("support", "smallest_first", "direct", "joint_predictive"):
            body += f"{tn}, {ARMS[arm].lower()} & " + " & ".join(
                f"{s[k][third][arm]['any_service']['mean']:.3f} / {s[k][third][arm]['served_share']['mean']:.3f}"
                for k in keys) + "\\\\\n"
        body += "\\midrule\n" if third == "smallest_third" else ""
    return table("Service for small and large boundary groups (descriptive): probability that a group receives any "
                 "certified service / mean served share of its deployment traffic, averaged over groups in the smallest "
                 "or largest third by planning traffic, thirty resplits, and five trained models.",
                 "tab:small-groups", header, body, len(keys))


INDIVIDUAL = paths.RESULTS / "small_groups_by_group" / "summary.json"


def small_groups_individual_table():
    if not INDIVIDUAL.exists():
        return ""
    s = json.loads(INDIVIDUAL.read_text())["cells"]
    names = {"hwu": "HWU", "clinc": "CLINC150", "cifar100": "CIFAR-100"}
    keys = sorted(s, key=lambda k: ("hwu clinc cifar100".split().index(k.split("|")[0]), k))
    header = "Groups, design & " + " & ".join(
        f"{names[k.split('|')[0]]} {ARCH[k.split('|')[1]]} ${k.split('|')[2][0]}={k.split('|')[2][1:]}$" for k in keys)

    def entry(c):
        out = f"{c['gain']} / {c['unchanged']} ({c['never_served']}) / {c['loss']}"
        return out + (f", {fmt(c['largest_fall'])}" if c["loss"] else "")

    body = ""
    for scope, sn in (("all", "All groups"), ("smallest_third", "Smallest third")):
        for arm in ("smallest_first", "direct", "joint_predictive"):
            body += f"{sn}, {ARMS[arm].lower()} & " + " & ".join(entry(s[k]["arms"][arm][scope]) for k in keys) + "\\\\\n"
        body += "\\midrule\n" if scope == "all" else ""
    return table("Group-by-group comparison with support balancing (descriptive): numbers of declared groups whose "
                 "probability of any certified service rises / is unchanged (of which served by neither design) / "
                 "falls, followed by the largest fall. Each probability is a mean over thirty resplits and five "
                 "trained models; groups are ranked by mean planning traffic.",
                 "tab:small-groups-individual", header, body, len(keys))


def main():
    dev = json.loads(DEV.read_text())
    pro = json.loads(PRO.read_text())
    syn = json.loads(SYN.read_text())
    tex = "% Generated by bandit_tool/reporting/tables.py from saved summaries; do not edit by hand.\n"
    tex += decomposition(dev)
    tex += protocol_table(dev["part_b"], "HWU development run of the frozen protocol: mean certified coverage of "
                          "every arm under cross-fitted planning (five models, thirty resplits each), scenarios with "
                          "at least one certified unit, scenario-balanced coverage, and units given zero level.",
                          "tab:hwu-protocol")
    tex += hypotheses_table(pro)
    tex += procedures_table(dev, pro)
    tex += uncertainty_table(dev, pro)
    tex += synthetic_table(syn)
    tex += small_groups_table()
    tex += small_groups_individual_table()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(tex)
    print("wrote", OUT, len(tex), "characters")


if __name__ == "__main__":
    main()
