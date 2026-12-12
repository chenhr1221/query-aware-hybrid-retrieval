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

The expected output reports 3,600 and 3,876 verified top-ten lists and 36 summary metrics per collection. The checker matches all stored method scores, including ablations, to the recorded ranking for the selected weight. It also checks document IDs, judgments, the grid, the oracle and the reassigned mean. It does not retrain policies.

## Reproduce from source

Use a fresh Python 3.10 environment. In PowerShell, activate it with `.\.venv\Scripts\Activate.ps1`. On Linux or macOS use `source .venv/bin/activate`.

```sh
python -m venv .venv
# Activate the environment, then run the following commands.
python -m pip install -r requirements.txt
python retrieval.py
python prepare.py --device cpu
python run.py --output rerun
python verify.py --output rerun
python analyze.py --output rerun --figure rerun/weights.pdf
```

The first full run needs network access to Hugging Face and the BEIR data host. The original run used Windows, Python 3.10.9, an Intel Core i5-12500H and four PyTorch threads. Hardware, BLAS and library builds can change timings and break close floating-point ties. The cited measurements remain in `results/`. The commands above write a separate copy in `rerun/`. To regenerate only the sensitivity statistics and chart from the checked-in rankings, run `python verify.py` followed by `python analyze.py --figure rerun/weights.pdf`.

## Design

- `research/EXPERIMENT_PLAN.md` records the ARIS-assisted protocol. The near-neighbor exclusion and cluster bootstrap are post-hoc sensitivity checks. The text filter removes training queries that match a test query after lowercasing and collapsing whitespace, leaving 807 and 2,586 training queries. No test grades enter fitting. Similar queries and shared documents remain across splits.
- `prepare.py` checks BEIR archive hashes and embeds titles plus text with [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41), capped at 256 tokens. Keep the archive names `scifact.zip` and `nfcorpus.zip` in `cache/` if downloading manually.
- `retrieval.py` implements BM25, full-list RRF, min–max normalization per query and channel, feature extraction, multi-output ridge regression, and metrics. The lexical weight ranges from 0 to 1 in steps of 0.1. Grade zero includes unjudged documents.
- `run.py` fits each constant and adaptive policy on training nDCG, applies cross-collection transfer and five ablations, and stores the rankings. The paired bootstrap and reassignment analysis use 10,000 draws each with a generator initialized at 2026. Timing uses seed 19 with 10 warm-up and 100 measured queries per dataset. The online timer includes query encoding, scoring and sorting with document indexes in memory.
- `analyze.py` reports near-duplicate sensitivity, resamples clusters defined by identical sets of document IDs and grades (seed 27), summarizes latency and draws the weight curves.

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
| `sensitivity.json` | Query similarity counts, cluster intervals and latency percentiles |

The numerical grid in CSV can contain floating-point values such as 0.30000000000000004. Match these to the one-decimal ranking labels. The experiment uses IDs sorted as strings to resolve document ties. No raw corpus texts or model weights are included. The original data and model remain subject to their respective terms.

## Sources

- [BEIR](https://arxiv.org/abs/2104.08663) and its [dataset distribution](https://github.com/beir-cellar/beir#beir-datasets)
- [SciFact](https://aclanthology.org/2020.emnlp-main.609/) and [NFCorpus](https://www.cl.uni-heidelberg.de/~riezler/publications/papers/ECIR2016.pdf)
- [Analysis of fusion functions](https://arxiv.org/abs/2210.11934) and [reciprocal rank fusion](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf)
- [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep) with Codex assisted the research workflow, implementation and checks.
