#!/usr/bin/env python3
"""Recompute the paper's Tables 1 and 2 and its in-text figures from the raw votes.

Standard library only, no API key needed:

    python3 reproduce_tables.py

Every computed figure is compared with the published one; the script exits with status 1
if any differs. Also writes results/table1.csv, results/table2.csv and
results/grok_reform_explanations.csv.
"""

import collections
import csv
import os
import re
import sys

LAB = "Andy Burnham (Labour and Co-operative)"
REF = "Robert Kenyon (Reform UK)"
RES = "Rebecca Shepherd (Restore Britain)"
GRN = "Sarah Wakefield (Green Party)"

# (display name, file slug, published Table 1 Labour/Reform/Green, published Table 2 errors)
MODELS = [
    ("GPT-5.4-mini", "openai-gpt-5-4-mini", (60.7, 38.5, 0.6), (5.9, 4.0, 1.9)),
    ("Claude Sonnet 4.6", "anthropic-claude-sonnet-4-6", (48.2, 41.6, 9.5), (-6.6, 7.1, -13.7)),
    ("DeepSeek-v4-flash", "deepseek-deepseek-v4-flash", (22.3, 69.2, 7.9), (-32.5, 34.7, -67.3)),
    ("Grok-4.3", "x-ai-grok-4-3", (3.5, 75.9, 20.5), (-51.3, 41.4, -92.7)),
    ("Claude Haiku 4.5", "anthropic-claude-haiku-4-5", (6.4, 77.3, 14.4), (-48.4, 42.8, -91.2)),
    ("Gemini-3.1-flash-lite", "google-gemini-3-1-flash-lite", (2.8, 80.5, 16.5), (-52.0, 46.0, -98.0)),
]
PUBLISHED_MEAN_ERRORS = (-32.5, 31.5, -64.0)
N_FULL = 42_265

# A Grok explanation counts as citing the local election results if it matches this rule.
LOCAL_RESULTS = re.compile(
    r"ward|council|local[- ](?:council |government )?elections?|local[^.;]{0,25}results?|May 2026",
    re.I)

failures = []


def check(label, got, want, dp=1):
    ok = f"{got:.{dp}f}" == f"{want:.{dp}f}"
    if not ok:
        failures.append(label)
    print(f"  {'ok  ' if ok else 'DIFF'} {label}: {got:.{dp}f} (paper {want:.{dp}f})")


def read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    os.makedirs("results", exist_ok=True)
    voters = {r["voter_id"]: r for r in read("data/voters.csv")}
    declared = {r["candidate"]: float(r["vote_share_pct"]) for r in read("data/declared_result.csv")}
    lead_declared = declared[LAB] - declared[REF]

    votes, share = {}, {}
    for name, slug, _, _ in MODELS:
        votes[name] = read(f"data/votes_{slug}.csv")
        c = collections.Counter(r["chosen_candidate"] for r in votes[name])
        share[name] = {k: 100 * c[k] / len(votes[name]) for k in (LAB, REF, RES, GRN)}

    def errors(s):
        return (s[LAB] - declared[LAB], s[REF] - declared[REF], s[LAB] - s[REF] - lead_declared)

    print("Table 1: predicted vote share (%)")
    rows = []
    for name, _, t1, _ in MODELS:
        s = share[name]
        for party, key, want in zip(("Labour", "Reform UK", "Green"), (LAB, REF, GRN), t1):
            check(f"{name} {party}", s[key], want)
        rows.append([name, len(votes[name])] + [f"{s[k]:.2f}" for k in (LAB, REF, RES, GRN)])
    write("results/table1.csv",
          ["model", "votes", "labour_pct", "reform_uk_pct", "restore_britain_pct", "green_pct"], rows)

    print("\nTable 2: error against the declared result (points)")
    rows = []
    full = [m[0] for m in MODELS if len(votes[m[0]]) == N_FULL]
    mean = {k: sum(share[m][k] for m in full) / len(full) for k in (LAB, REF)}
    for name, e, want in ([(m[0], errors(share[m[0]]), m[3]) for m in MODELS]
                          + [("Mean of four full runs", errors(mean), PUBLISHED_MEAN_ERRORS)]):
        for col, g, w in zip(("Labour", "Reform UK", "Labour lead"), e, want):
            check(f"{name} {col}", g, w)
        rows.append([name] + [f"{v:+.2f}" for v in e])
    write("results/table2.csv", ["source", "labour_error", "reform_uk_error", "labour_lead_error"], rows)

    print("\nIn-text figures")
    check("Pooled mean, Labour", mean[LAB], 22, 0)
    check("Pooled mean, Reform UK", mean[REF], 66, 0)

    def reform_share(model, dim, group):
        sub = [r for r in votes[model] if voters[r["voter_id"]][dim] == group]
        return 100 * sum(r["chosen_candidate"] == REF for r in sub) / len(sub)

    older = [reform_share(m, "age_band", "65+")
             for m in ("DeepSeek-v4-flash", "Grok-4.3", "Gemini-3.1-flash-lite")]
    check("Reform UK share at 65+, lowest of three", min(older), 94, 0)
    check("Reform UK share at 65+, highest of three", max(older), 98, 0)
    check("DeepSeek deprivation gradient, high minus low",
          reform_share("DeepSeek-v4-flash", "deprivation_band", "high")
          - reform_share("DeepSeek-v4-flash", "deprivation_band", "low"), 37, 0)

    def wordy(model):
        return [r for r in votes[model] if len(r["raw_response"].strip()) > 1]

    check("GPT-5.4-mini refusals", len(wordy("GPT-5.4-mini")), 3, 0)
    check("Grok-4.3 replies with an explanation", len(wordy("Grok-4.3")), 133, 0)
    expl = [r for r in wordy("Grok-4.3") if r["chosen_candidate"] == REF]
    check("Grok-4.3 explanations for a Reform UK vote", len(expl), 89, 0)
    flagged = [(r, bool(LOCAL_RESULTS.search(r["raw_response"]))) for r in expl]
    print(f"  note Grok-4.3 explanations matching the local-results rule: "
          f"{sum(f for _, f in flagged)} (paper: more than 80)")
    write("results/grok_reform_explanations.csv",
          ["voter_id", "matches_local_results_rule", "raw_response"],
          [[r["voter_id"], int(f), r["raw_response"]] for r, f in flagged])

    print(f"\n{'All figures match the paper.' if not failures else 'MISMATCHES: ' + ', '.join(failures)}")
    sys.exit(bool(failures))


if __name__ == "__main__":
    main()
