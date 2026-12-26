# Model effects in LLM-simulated respondents: the Makerfield by-election

Code and data for:

> Ransom J and Whittle R. Model effects and the limits of LLM-simulated respondents in
> market research. *International Journal of Market Research*, forthcoming.

We asked six large language models to vote as the same synthetic electorate in the
Makerfield by-election of 18 June 2026. Given identical inputs, they disagreed on the
winner. The predictions were
[published on Reskilled](https://reskilled.substack.com/p/simulating-the-makerfield-by-election)
after polls closed and before the result was declared.

| Model | Votes | Labour % | Reform UK % | Green % |
|---|---:|---:|---:|---:|
| GPT-5.4-mini | 42,265 | 60.7 | 38.5 | 0.6 |
| Claude Sonnet 4.6 | 423 | 48.2 | 41.6 | 9.5 |
| DeepSeek-v4-flash | 42,265 | 22.3 | 69.2 | 7.9 |
| Grok-4.3 | 42,265 | 3.5 | 75.9 | 20.5 |
| Claude Haiku 4.5 | 423 | 6.4 | 77.3 | 14.4 |
| Gemini-3.1-flash-lite | 42,265 | 2.8 | 80.5 | 16.5 |
| **Declared result** | | **54.8** | **34.5** | **0.7** |

## Reproduce the paper's figures

No API key is needed. The first script uses only the Python standard library.

```bash
python3 reproduce_tables.py       # Tables 1 and 2 and in-text figures, checked against the paper

pip install -r requirements.txt
python3 analyse.py                # per-model results and comparison chart
python3 disaggregate.py           # results by sex, age, ethnicity and deprivation
```

## Contents

| Path | What it is |
|---|---|
| `inputs/makerfield_byelection_context.md` | Briefing sent with every call |
| `inputs/makerfield_byelection_candidates.md` | Candidate descriptions (the version sent is in `simulate.py`) |
| `inputs/demographics.md` | Constituency demographics (ONS) |
| `data/voters.csv` | The 42,265 synthetic voters |
| `data/votes_<model>.csv` | One row per vote, including ballot order and raw reply |
| `data/declared_result.csv` | Declared votes and shares, top five candidates ([UK Parliament](https://members.parliament.uk/constituency/4165/election/558)) |
| `results/` | Output of the analysis scripts |
| `build_voters.py` | Generates `data/voters.csv` (seeded, so it regenerates the same file) |
| `simulate.py` | Runs one model over the electorate through OpenRouter |

In the vote files, `candidate_order` lists the candidates as shown in that call (A first,
separated by `|`), and `timestamp` is in UTC.

## Run a new simulation

This makes paid API calls. Start with a small `--limit`.

```bash
cp .env.example .env              # then add your OpenRouter key
python3 simulate.py --model openai/gpt-5.4-mini --limit 25
python3 analyse.py --votes-dir runs --out-dir runs/results
```

Output goes to `runs/`, so the published votes are never changed. Re-running a command
resumes where it stopped. The defaults (temperature 1.0, reasoning effort `minimal`,
2,000 output tokens) are the settings used in the paper.

## Notes and limitations

- **Votes will not regenerate exactly.** Temperature is 1.0, ballot order was not seeded,
  and providers may update or withdraw models.
- **The Claude runs are 1% samples**: the first 423 voters in `voters.csv`.
- **Personas are deliberately thin.** Sex, age, ethnicity and deprivation are sampled
  independently, without their real-world correlations, and turnout is uniform.
- **Ethnicity results need caution.** Minority subgroups are small, and the patterns may
  reflect model stereotypes. They are not evidence about how real people vote.
- **Refusals.** Three GPT-5.4-mini replies were refusals that the parser read as votes.
  They are left in the data as recorded.
- **Cost and token use** were not logged per vote in the published runs. `simulate.py` now
  records them.
- **Grok-4.3 explanations.** The paper reports that more than 80 of the 89 explanations for a
  Reform UK vote cited the local election results. All 89 are in
  `results/grok_reform_explanations.csv`.

## Licence and citation

Code is under the [MIT License](LICENSE). Data, inputs and results are under
[CC BY 4.0](LICENSE-DATA.md), except third-party source statistics, which keep their
original terms. Please cite the paper; see `CITATION.cff`.

The version used for the paper (v1.0.0) is archived on Zenodo:
[10.5281/zenodo.25660598](https://doi.org/10.5281/zenodo.25660598).
