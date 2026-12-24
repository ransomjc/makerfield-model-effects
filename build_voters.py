#!/usr/bin/env python3
"""Generate the simulated Makerfield electorate.

Produces data/voters.csv: one row per simulated voter (42,265 = 76,845 electorate x 55%
turnout). Each demographic dimension is sampled *independently* from its marginal
distribution (we have marginals only, not the joint distribution), so e.g. the gender
balance is the same across every age band. The RNG is seeded so the electorate is
reproducible and identical across all model runs.

Sources: inputs/demographics.md (sex, age, ethnicity, deprivation).
"""

import csv
import random

SEED = 20260618
N_VOTERS = 42_265
OUT_PATH = "data/voters.csv"

# --- Marginal distributions (label, weight). Weights need not sum to 1; random.choices
# normalises them. Values taken from inputs/demographics.md. -----------------------------------

# Sex
SEX = [("female", 50.4), ("male", 49.6)]

# Age: 18+ only. Under-18s dropped; the five adult bands keep their raw mid-2022 counts
# as weights, which renormalises them across the adult population.
AGE = [
    ("18-24", 7_412),
    ("25-34", 12_607),
    ("35-49", 19_188),
    ("50-64", 21_758),
    ("65+", 21_746),
]

# Ethnicity: census rows collapsed into broad groups, summing their constituency counts.
# (key, persona descriptor, weight)
ETHNICITY = [
    ("White British", "White British", 97_474),
    ("Other White", "White", 1_734 + 358),                       # Other White + Irish
    ("Asian", "Asian", 264 + 242 + 253 + 399 + 36),              # Pak/Ind/Chi/Other Asian/Bang
    ("Black", "Black", 538 + 79 + 78),                           # African/Caribbean/Other Black
    ("Mixed", "mixed-race", 359 + 275 + 177 + 262),             # White&Asian/&BlackCarib/&BlackAfr/OtherMixed
    ("Arab/Other", "minority-ethnic", 126 + 364 + 83 + 55),     # Arab/Any other/Gypsy/Roma
]

# Deprivation -> plain-language band (band, weight). 3- and 4-dimension households merged.
DEPRIVATION = [
    ("low", 47.3),            # not deprived in any dimension
    ("low-to-medium", 33.0),  # deprived in one dimension
    ("medium", 15.6),         # deprived in two dimensions
    ("high", 4.2),            # deprived in three or four dimensions
]


def _article(word: str) -> str:
    """'a' / 'an' for the word that follows."""
    return "an" if word[0].lower() in "aeiou" else "a"


def make_persona(age: str, sex: str, ethnicity_desc: str, dep_band: str) -> str:
    sex_noun = "woman" if sex == "female" else "man"
    if age == "65+":
        lead = ethnicity_desc
        who = f"{_article(lead)} {ethnicity_desc} {sex_noun} aged 65 or older"
    else:
        who = f"a {age} year old {ethnicity_desc} {sex_noun}"
    return (
        f"You are {who}. You live in a household with {dep_band} deprivation "
        f"in Makerfield."
    )


def weighted_labels(items, k, rng):
    """items: list of (label, ..., weight) tuples; returns k sampled rows (full tuples)."""
    weights = [it[-1] for it in items]
    return rng.choices(items, weights=weights, k=k)


def main():
    rng = random.Random(SEED)

    sexes = weighted_labels(SEX, N_VOTERS, rng)
    ages = weighted_labels(AGE, N_VOTERS, rng)
    eths = weighted_labels(ETHNICITY, N_VOTERS, rng)
    deps = weighted_labels(DEPRIVATION, N_VOTERS, rng)

    counts = {"sex": {}, "age": {}, "ethnicity": {}, "deprivation": {}}

    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["voter_id", "age_band", "sex", "ethnicity", "deprivation_band", "persona_text"])
        for i in range(N_VOTERS):
            age = ages[i][0]
            sex = sexes[i][0]
            eth_key, eth_desc = eths[i][0], eths[i][1]
            dep = deps[i][0]
            persona = make_persona(age, sex, eth_desc, dep)
            w.writerow([i + 1, age, sex, eth_key, dep, persona])

            counts["sex"][sex] = counts["sex"].get(sex, 0) + 1
            counts["age"][age] = counts["age"].get(age, 0) + 1
            counts["ethnicity"][eth_key] = counts["ethnicity"].get(eth_key, 0) + 1
            counts["deprivation"][dep] = counts["deprivation"].get(dep, 0) + 1

    print(f"Wrote {N_VOTERS:,} voters to {OUT_PATH}\n")
    for dim, c in counts.items():
        print(f"{dim}:")
        for label, n in sorted(c.items(), key=lambda kv: -kv[1]):
            print(f"  {label:<16} {n:>6,}  {100 * n / N_VOTERS:5.2f}%")
        print()


if __name__ == "__main__":
    main()
