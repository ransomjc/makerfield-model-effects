#!/usr/bin/env python3
"""Summarise the vote CSVs into per-model results and a comparison chart.

Scans data/votes_<slug>.csv files (or another folder: --votes-dir runs --out-dir runs/results), writes one results CSV per model into results/
(candidate, votes, percentage), a combined wide percentage table, and a grouped bar
chart comparing the fully-complete models (the top candidates, with the rest grouped as
"Others"). Re-run whenever a model finishes.
"""

import argparse
import csv
import collections
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# Prefer Roboto (Bold used for emphasis), with sans-serif fallbacks. Register whatever
# is available so the chart renders consistently.
_FONT_CANDIDATES = [
    os.path.expanduser("~/Library/Fonts/Roboto-VariableFont_wdth,wght.ttf"),
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Avenir Next Condensed.ttc",
]
for _path in _FONT_CANDIDATES:
    if os.path.exists(_path):
        try:
            font_manager.fontManager.addfont(_path)
        except Exception:
            pass
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Roboto", "Helvetica Neue", "Arial", "DejaVu Sans"]
EMPH = "bold"   # weight used for the title, axis labels and value labels

from simulate import CANDIDATES  # canonical candidate names + order

N_FULL = 42_265              # a run is "complete" when it has this many votes
TOP_SHARE_THRESHOLD = 1.0    # candidates below this % (in every model) are grouped as Others
VOTES_DIR = "data"
RESULTS_DIR = "results"

# Short label + party tag + muted party colour, for the chart.
PARTY = {
    "Robert Kenyon (Reform UK)": ("Kenyon", "Reform", "#8AB0D0"),       # muted light blue
    "Andy Burnham (Labour and Co-operative)": ("Burnham", "Labour", "#C0504D"),  # muted red
    "Sarah Wakefield (Green Party)": ("Wakefield", "Green", "#84A98C"),  # muted sage
    "Michael Winstanley (Conservative)": ("Winstanley", "Con", "#5B7C99"),
    "Jake Austin (Liberal Democrats)": ("Austin", "Lib Dem", "#D2A45C"),
}
OTHERS_COLOUR = "#B3ABA1"  # warm grey

# Tidy display names for the x-axis (model clusters).
MODEL_NAMES = {
    "openai-gpt-5-4-mini": "GPT-5.4-mini",
    "x-ai-grok-4-3": "Grok-4.3",
    "google-gemini-3-1-flash-lite": "Gemini-3.1-flash-lite",
    "anthropic-claude-sonnet-4-6": "Claude Sonnet 4.6",
    "anthropic-claude-haiku-4-5": "Claude Haiku 4.5",
    "deepseek-deepseek-v4-flash": "DeepSeek-v4-flash",
}
# Left-to-right roughly Labour-leaning -> Reform-leaning, so the chart reads as a spectrum.
MODEL_ORDER = ["openai-gpt-5-4-mini", "anthropic-claude-sonnet-4-6",
               "deepseek-deepseek-v4-flash", "x-ai-grok-4-3",
               "anthropic-claude-haiku-4-5", "google-gemini-3-1-flash-lite"]


def model_slug_to_name(slug_file):
    base = os.path.basename(slug_file)[len("votes_"):-len(".csv")]
    return base


def tally(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    c = collections.Counter(r["chosen_candidate"] or "(unparsed)" for r in rows)
    return len(rows), c


def main():
    global RESULTS_DIR
    ap = argparse.ArgumentParser(description="Tally votes and draw the comparison chart.")
    ap.add_argument("--votes-dir", default=VOTES_DIR)
    ap.add_argument("--out-dir", default=RESULTS_DIR)
    args = ap.parse_args()
    RESULTS_DIR = args.out_dir
    os.makedirs(RESULTS_DIR, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.votes_dir, "votes_*.csv")))
    if not files:
        print("No votes_*.csv files found.")
        return

    models = {}  # name -> (n, Counter)
    for f in files:
        name = model_slug_to_name(f)
        n, c = tally(f)
        models[name] = (n, c)

        # Per-model results CSV.
        out = os.path.join(RESULTS_DIR, f"{name}_results.csv")
        with open(out, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["candidate", "votes", "percentage"])
            for cand, v in c.most_common():
                w.writerow([cand, v, f"{100 * v / n:.2f}"])
        status = "complete" if n == N_FULL else f"PARTIAL {100*n/N_FULL:.0f}% sample"
        print(f"  {name}: {n:,} votes ({status}) -> {out}")

    # Combined wide percentage table across complete models only.
    complete = {m: (n, c) for m, (n, c) in models.items() if n == N_FULL}
    if complete:
        cand_order = [name for name, _ in CANDIDATES]
        cols = list(complete.keys())
        summary = os.path.join(RESULTS_DIR, "summary_percentages.csv")
        with open(summary, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["candidate"] + [f"{m}_votes" for m in cols] + [f"{m}_pct" for m in cols])
            for cand in cand_order:
                votes = [complete[m][1].get(cand, 0) for m in cols]
                pcts = [f"{100 * complete[m][1].get(cand, 0) / complete[m][0]:.2f}" for m in cols]
                if any(votes):
                    w.writerow([cand] + votes + pcts)
        print(f"  summary (complete models) -> {summary}")
        make_chart(complete)
    else:
        print("No complete (42,265-vote) models yet — skipping comparison chart.")


def make_chart(complete):
    """Grouped bar chart: clustered by model, one bar per candidate (+ Others)."""
    # Models on the x-axis, in preferred order.
    models = [m for m in MODEL_ORDER if m in complete]
    models += [m for m in complete if m not in models]

    def share(m, cand):
        n, c = complete[m]
        return 100 * c.get(cand, 0) / n

    # Candidates (the bar series): those clearing the threshold in any model; rest -> Others.
    # Ordered alphabetically by candidate short name (Burnham, Kenyon, Wakefield), Others last.
    all_cands = [name for name, _ in CANDIDATES]
    sig = [c for c in all_cands if max(share(m, c) for m in models) >= TOP_SHARE_THRESHOLD]
    sig.sort(key=lambda c: PARTY[c][0])
    categories = sig + ["__OTHERS__"]

    def val(m, cand):
        if cand == "__OTHERS__":
            return 100 - sum(share(m, c) for c in sig)
        return share(m, cand)

    def colour(cand):
        return OTHERS_COLOUR if cand == "__OTHERS__" else PARTY[cand][2]

    def label(cand):
        if cand == "__OTHERS__":
            return "Others"
        short, party, _ = PARTY[cand]
        return f"{short} ({party})"

    x = range(len(models))
    nc = len(categories)
    cluster_w = 0.86          # wide clusters so bars group tightly, little gap between models
    width = cluster_w / nc

    fig, ax = plt.subplots(figsize=(10, 5.8))
    # Leave a generous top margin for a left-aligned title block + legend (editorial style).
    fig.subplots_adjust(left=0.06, right=0.98, top=0.74, bottom=0.10)

    for j, cand in enumerate(categories):
        offs = [xi + (j - (nc - 1) / 2) * width for xi in x]
        vals = [val(m, cand) for m in models]
        bars = ax.bar(offs, vals, width, label=label(cand), color=colour(cand),
                      edgecolor="white", linewidth=0.4)
        for b, v in zip(bars, vals):
            if v >= 1:
                ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}%",
                        ha="center", va="bottom", fontsize=9, fontweight=EMPH,
                        color="#000000")

    ax.set_xticks(list(x))
    ax.set_xticklabels([MODEL_NAMES.get(m, m) for m in models], fontsize=10.5,
                       fontweight=EMPH, color="#222222")
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0", "25", "50", "75", "100%"], fontsize=9, color="#888888")

    # Left-aligned title block, anchored to the figure's left margin (Datawrapper-style).
    fig.text(0.06, 0.95, "Makerfield by-election simulation — vote share by model",
             ha="left", va="top", fontsize=16, fontweight=EMPH, color="#111111")
    fig.text(0.06, 0.895, f"Full electorate · {N_FULL:,} simulated voters per model",
             ha="left", va="top", fontsize=10.5, color="#777777")
    # Legend as a left-aligned row beneath the subtitle.
    ax.legend(frameon=False, ncol=len(categories), loc="lower left",
              bbox_to_anchor=(-0.005, 1.01), fontsize=9.5, handlelength=1.1,
              handletextpad=0.5, columnspacing=1.4, borderaxespad=0)

    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines[["bottom"]].set_color("#cccccc")
    ax.tick_params(length=0)
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.5, len(models) - 0.5)
    ax.grid(axis="y", alpha=0.35, linewidth=0.6)
    ax.set_axisbelow(True)
    out = os.path.join(RESULTS_DIR, "comparison_chart.png")
    fig.savefig(out, dpi=300)
    print(f"  chart -> {out}")


if __name__ == "__main__":
    main()
