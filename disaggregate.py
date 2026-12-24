#!/usr/bin/env python3
"""Break the vote CSVs down by voter demographics (gender, age, ethnicity, deprivation).

Every vote row carries a `voter_id`; `data/voters.csv` keys all four demographic dimensions to
that same id, so any subgroup cut is just a join on `voter_id`. For each requested
dimension this writes one wide CSV per model into results/disaggregated/ (candidate rows ×
subgroup columns, votes + %) and a faceted comparison chart over the complete models.

    python3 disaggregate.py                       # all four dimensions
    python3 disaggregate.py --by sex              # one dimension
    python3 disaggregate.py --by sex,age_band     # several

CAVEAT: the electorate is sampled independently per dimension (see build_voters.py), so
single-dimension cuts (this script's output) are meaningful, but they reflect the model's
response to each trait in isolation — there is no real joint structure to recover.
"""

import argparse
import collections
import csv
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reuse the shared styling (Roboto registration happens on import) and metadata.
from analyse import (PARTY, OTHERS_COLOUR, MODEL_NAMES, MODEL_ORDER, N_FULL, EMPH,
                     model_slug_to_name)
from simulate import CANDIDATES

VOTERS_CSV = os.path.join("data", "voters.csv")
OUT_DIR = os.path.join("results", "disaggregated")
TOP_SHARE_THRESHOLD = 1.0   # candidates below this % in every cell are grouped as Others

# Dimensions we can split on, with a sensible subgroup display order.
DIMENSIONS = {
    "sex": ["female", "male"],
    "age_band": ["18-24", "25-34", "35-49", "50-64", "65+"],
    "deprivation_band": ["low", "low-to-medium", "medium", "high"],
    # ethnicity ordered largest-first; filled in from the data at runtime.
    "ethnicity": ["White British", "Other White", "Asian", "Mixed", "Black", "Arab/Other"],
}


def load_voters():
    return {r["voter_id"]: r for r in csv.DictReader(open(VOTERS_CSV, encoding="utf-8"))}


def subgroups_present(voters, dim):
    """Preferred order, restricted to subgroups that actually occur."""
    present = {v[dim] for v in voters.values()}
    ordered = [s for s in DIMENSIONS[dim] if s in present]
    ordered += sorted(present - set(ordered))   # any unexpected value, appended
    return ordered


def tally_by(path, voters, dim):
    """-> {subgroup: Counter(candidate)}, {subgroup: n}."""
    by = collections.defaultdict(collections.Counter)
    n = collections.Counter()
    for r in csv.DictReader(open(path, encoding="utf-8")):
        v = voters.get(r["voter_id"])
        if not v:
            continue
        g = v[dim]
        by[g][r["chosen_candidate"] or "(unparsed)"] += 1
        n[g] += 1
    return by, n


def write_model_csv(name, dim, by, n, subgroups):
    out = os.path.join(OUT_DIR, f"{dim}__{name}.csv")
    cands = [c for c, _ in CANDIDATES] + ["(unparsed)"]
    cands = [c for c in cands if any(by[g].get(c, 0) for g in subgroups)]
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        header = ["candidate"]
        for g in subgroups:
            header += [f"{g}_votes", f"{g}_pct"]
        w.writerow(header)
        for cand in cands:
            row = [cand]
            for g in subgroups:
                v = by[g].get(cand, 0)
                row += [v, f"{100 * v / n[g]:.2f}" if n[g] else "0.00"]
            w.writerow(row)
    return out


def make_chart(dim, per_model, subgroups):
    """Faceted bar chart: one subplot per complete model; subgroups on x, candidates as
    series (shared across facets so colour/legend are consistent)."""
    models = [m for m in MODEL_ORDER if m in per_model]
    models += [m for m in per_model if m not in models]
    if not models:
        return None

    def share(m, g, cand):
        by, n = per_model[m]
        return 100 * by[g].get(cand, 0) / n[g] if n[g] else 0.0

    # Series = candidates clearing the threshold in any model/subgroup cell; rest -> Others.
    # Ordered alphabetically by candidate short name (Burnham, Kenyon, Wakefield), Others last.
    all_cands = [c for c, _ in CANDIDATES]
    sig = [c for c in all_cands
           if max(share(m, g, c) for m in models for g in subgroups) >= TOP_SHARE_THRESHOLD]
    sig.sort(key=lambda c: PARTY[c][0])
    categories = sig + ["__OTHERS__"]

    def val(m, g, cand):
        if cand == "__OTHERS__":
            return 100 - sum(share(m, g, c) for c in sig)
        return share(m, g, cand)

    colour = lambda c: OTHERS_COLOUR if c == "__OTHERS__" else PARTY[c][2]

    def label(c):
        if c == "__OTHERS__":
            return "Others"
        short, party, _ = PARTY[c]
        return f"{short} ({party})"

    ncols = 2 if len(models) > 1 else 1
    nrows = (len(models) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.0 * ncols, 4.6 * nrows),
                             squeeze=False)
    axes_flat = [ax for row in axes for ax in row]

    x = range(len(subgroups))
    nc = len(categories)
    cluster_w = 0.86          # compact: bars group tightly within each subgroup
    width = cluster_w / nc
    for ax, m in zip(axes_flat, models):
        for j, cand in enumerate(categories):
            offs = [xi + (j - (nc - 1) / 2) * width for xi in x]
            vals = [val(m, g, cand) for g in subgroups]
            bars = ax.bar(offs, vals, width, label=label(cand), color=colour(cand),
                          edgecolor="white", linewidth=0.4)
            for b, v in zip(bars, vals):
                if v >= 3:    # label all but the slivers, to keep crowded facets legible
                    ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%",
                            ha="center", va="bottom", fontsize=7, fontweight=EMPH,
                            color="#000000")
        ax.set_xticks(list(x))
        ax.set_xticklabels(subgroups, fontsize=9, fontweight=EMPH, color="#222222")
        ax.set_title(MODEL_NAMES.get(m, m), fontsize=12, fontweight=EMPH, loc="left",
                     color="#111111")
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_yticklabels(["0", "25", "50", "75", "100%"], fontsize=8, color="#888888")
        ax.set_ylim(0, 110)   # headroom so value labels on ~100% bars clear the panel title
        ax.set_xlim(-0.5, len(subgroups) - 0.5)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines[["bottom"]].set_color("#cccccc")
        ax.tick_params(length=0)
        ax.grid(axis="y", alpha=0.35, linewidth=0.6)
        ax.set_axisbelow(True)
    for ax in axes_flat[len(models):]:
        ax.set_visible(False)

    pretty = dim.replace("_", " ")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    # Left-aligned bold title block (matches the main comparison chart).
    fig.text(0.02, 0.99, f"Makerfield simulation — vote share by {pretty}",
             ha="left", va="top", fontsize=16, fontweight=EMPH, color="#111111")
    fig.text(0.02, 0.955, f"Full electorate · {N_FULL:,} simulated voters per model · "
             "share within each subgroup", ha="left", va="top", fontsize=10, color="#777777")
    fig.legend(handles, labels, frameon=False, ncol=len(categories),
               loc="lower center", bbox_to_anchor=(0.5, -0.01), fontsize=9.5,
               handlelength=1.1, handletextpad=0.5, columnspacing=1.4)
    fig.tight_layout(rect=[0, 0.04, 1, 0.92])
    out = os.path.join(OUT_DIR, f"by_{dim}.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    global OUT_DIR
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--by", default=",".join(DIMENSIONS),
                    help="comma-separated dimensions: " + ", ".join(DIMENSIONS))
    ap.add_argument("--votes-dir", default="data")
    ap.add_argument("--out-dir", default=OUT_DIR)
    args = ap.parse_args()
    OUT_DIR = args.out_dir

    dims = [d.strip() for d in args.by.split(",") if d.strip()]
    bad = [d for d in dims if d not in DIMENSIONS]
    if bad:
        ap.error(f"unknown dimension(s): {', '.join(bad)}; choose from {', '.join(DIMENSIONS)}")

    os.makedirs(OUT_DIR, exist_ok=True)
    voters = load_voters()
    files = sorted(glob.glob(os.path.join(args.votes_dir, "votes_*.csv")))
    if not files:
        print("No votes_*.csv files found.")
        return

    for dim in dims:
        subgroups = subgroups_present(voters, dim)
        print(f"\n# {dim}  ({', '.join(subgroups)})")
        complete = {}
        for f in files:
            name = model_slug_to_name(f)
            by, n = tally_by(f, voters, dim)
            out = write_model_csv(name, dim, by, n, subgroups)
            total = sum(n.values())
            tag = "complete" if total == N_FULL else f"PARTIAL {100*total/N_FULL:.0f}%"
            print(f"  {name}: {total:,} votes ({tag}) -> {out}")
            if total == N_FULL:
                complete[name] = (by, n)
        if complete:
            chart = make_chart(dim, complete, subgroups)
            print(f"  chart -> {chart}")
        else:
            print("  (no complete models — skipping chart)")


if __name__ == "__main__":
    main()
