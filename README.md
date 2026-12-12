# Query-aware hybrid retrieval

Can a model choose the BM25 weight per query more effectively than a single weight fitted on the same training judgments? This repository contains the retrieval code, individual rankings, measurements and analysis for a controlled comparison on the [BEIR](https://github.com/beir-cellar/beir) releases of SciFact and NFCorpus.

## Main result

| Test set | Queries | BM25 | MiniLM | RRF | Equal | Fixed | Adaptive | Paired 95% interval for Adaptive minus Fixed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SciFact | 300 | .6634 | .6451 | .6889 | .7121 | .7164 | .7229 | [−.0038, .0174] |
| NFCorpus | 323 | .3062 | .3167 | .3368 | .3445 | .3492 | .3521 | [−.0020, .0078] |

Scores are mean linear-gain nDCG@10. Both training splits select a lexical weight of 0.3. Adaptive weighting gives a small positive estimate on each dataset. Both paired intervals include zero. The weight-shuffling test in `diagnostics.json` addresses a different question. It compares the learned assignment with random permutations of the same weights.

## Quick verification on CPU

Run commands from the repository root. The checker uses only Python's standard library and downloads the original BEIR zip files if they are absent. No model or training is required for this step. Use normal Python with assertions enabled.

```sh
python verify.py
```

The expected output reports 3,600 and 3,876 verified top-ten lists and 36 summary metrics per collection. The checker matches all stored method scores, including ablations, to the recorded ranking for the selected weight. It also checks document IDs, judgments, the grid, the oracle and the reassigned mean. With the additional result files present it also checks 623 alternate RRF lists, the additional per-query controls, their means, the oracle split, and the empirical percentiles of saved refit draws. It prints counts of nDCG changes broken down by whether the set of retrieved positives changed. It does not retrain policies or reproduce the latency experiment.

## Reproduce from source

Use a fresh Python 3.10 environment. In PowerShell, activate it with `.\.venv\Scripts\Activate.ps1`. On Linux or macOS use `source .venv/bin/activate`.

```sh
python -m venv .venv
# Activate the environment, then run the following commands.
python -m pip install -r requirements.txt
python retrieval.py
python prepare.py --device cpu
python run.py --output rerun
python analyze.py --output rerun --figure rerun/weights.pdf
python robustness.py --output rerun
python rrf_check.py --output rerun
python verify.py --output rerun
python intervals.py --output rerun --figure rerun/intervals.pdf
```

The first full run needs network access to Hugging Face and the BEIR data host. The original run used Windows, Python 3.10.9, an Intel Core i5-12500H and four PyTorch threads. Hardware, BLAS and library builds can change timings and break close floating-point ties. The cited measurements remain in `results/`. The commands above write a separate copy in `rerun/`. To regenerate only the sensitivity statistics and chart from the checked-in rankings, run `python verify.py` followed by `python analyze.py --figure rerun/weights.pdf`.

## Design

- `research/EXPERIMENT_PLAN.md` records the ARIS-assisted protocol. The near-neighbor exclusion and cluster bootstrap are post-hoc sensitivity checks. The text filter removes training queries that match a test query after lowercasing and collapsing whitespace, leaving 807 and 2,586 training queries. No test grades enter fitting. Similar queries and shared documents remain across splits.
- `prepare.py` checks BEIR archive hashes and embeds titles plus text with [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41), capped at 256 tokens. Keep the archive names `scifact.zip` and `nfcorpus.zip` in `cache/` if downloading manually.
- `retrieval.py` implements BM25, full-list RRF, min–max normalization per query and channel, feature extraction, multi-output ridge regression, and metrics. The lexical weight ranges from 0 to 1 in steps of 0.1. Grade zero includes unjudged documents.
- `run.py` fits each constant and adaptive policy on training nDCG, applies cross-collection transfer and five ablations, and stores the rankings. The paired bootstrap and reassignment analysis use 10,000 draws each with a generator initialized at 2026. Timing uses seed 19 with 10 warm-up and 100 measured queries per dataset. The online timer includes query encoding, scoring and sorting with document indexes in memory.
- `analyze.py` reports near-duplicate sensitivity, resamples clusters defined by identical sets of document IDs and grades (seed 27), summarizes latency and draws the weight curves.

## Exploratory checks added during review

These checks follow the primary evaluation and did not change the primary policy, hyperparameters or timing samples.

- **Lexical ties.** In full-list RRF, even zero-scoring lexical documents receive a rank, with document ID breaking ties. `rrf_check.py` reproduces the original lists before setting the lexical contribution to zero for zero scores. With dense ranking unchanged, NFCorpus RRF nDCG rises from .3368 to .3451. The Adaptive minus alternate RRF interval is [−.0004, .0143]. The analogous SciFact aggregate stays unchanged.
- **Refits.** `robustness.py` resamples both splits independently with replacement 10,000 times per collection (seed 912). In each draw the policies share the same training and test rows. It reselects the constant, re-estimates the feature scaler and refits ridge. The central 95% ranges for Adaptive minus Fixed are [−.0102, .0174] and [−.0039, .0075]. The refits reuse the fixed index and cached utilities. Separate controls use the two score gaps or the four query features alone. A third check drops training neighbors at token-set Jaccard ≥ .8 and refits both policies on the smaller training set, keeping all test queries.
- **Overlap.** `analyze.py` also checks the subset with no judged positive shared with training. SciFact has 104 such queries and NFCorpus has none. Empty-subset estimates are stored as null. This differs from the similarity check that excludes test queries close to the retained training set.
- **Figures.** The first plot is generated by `analyze.py`. Run `python intervals.py --figure rerun/intervals.pdf` to plot the three resampling intervals directly from checked-in results. The query and cluster bootstraps hold fitted policies fixed. Only the refit interval varies the training rows.

## Result files

Each dataset folder under `results/` contains the following.

| File | Contents |
| --- | --- |
| `summary.csv` | Three test metrics at ten for twelve systems and variants |
| `queries.csv` | Query ID, weights, overlap, oracle, scores and paired differences |
| `rankings.csv` | Top ten document IDs for each query at all eleven weights and RRF |
| `grid.csv` | Training and test means for each weight and its adaptive selection count |
| `diagnostics.json` | Paired intervals, exclusions, oracle and reassignment statistics |
| `timings.csv` | Per-method wall times in milliseconds |
| `sensitivity.json` | Query similarity counts, judgment overlap, cluster intervals and latency percentiles |
| `controls.csv` | Four additional policy choices and their nDCG for each test query |
| `refits.csv` | Selected constant and paired mean difference in each bootstrap draw |
| `robustness.json` | Refit summaries, control means and oracle subgroup contributions |
| `rrf_positive.csv` and `rrf_positive.json` | Alternative RRF rankings, metrics and paired differences |

The numerical grid in CSV can contain floating-point values such as 0.30000000000000004. Match these to the one-decimal ranking labels. The experiment uses IDs sorted as strings to resolve document ties. No raw corpus texts or model weights are included. The original data and model remain subject to their respective terms.

## Sources

- [BEIR](https://arxiv.org/abs/2104.08663) and its [dataset distribution](https://github.com/beir-cellar/beir#beir-datasets)
- [SciFact](https://aclanthology.org/2020.emnlp-main.609/) and [NFCorpus](https://www.cl.uni-heidelberg.de/~riezler/publications/papers/ECIR2016.pdf)
- [Analysis of fusion functions](https://arxiv.org/abs/2210.11934) and [reciprocal rank fusion](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf)
- [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep) with Codex assisted the research workflow, implementation and checks.
