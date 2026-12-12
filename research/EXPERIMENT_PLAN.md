# Experiment plan

The unit is a query. On SciFact and NFCorpus (BEIR), can a query-dependent lexical weight improve nDCG@10 over a constant weight chosen with the same labels? How much room for improvement comes from matching a weight to a particular query?

## Protocol fixed before test scoring

- Use the original train and test qrels for each collection. Exclude any training query that exactly duplicates a test query after case and whitespace normalization. Do not use NFCorpus development labels. Fit separate policies per collection.
- Rank all documents using BM25 and frozen all-MiniLM-L6-v2. Use title followed by abstract. Min–max scale each channel per query for linear fusion. Break ties by ascending document ID. Use weights 0, 0.1, ..., 1 on BM25. Include 0.5, the train-optimal constant, and full-list reciprocal rank fusion with rank constant 60.
- Fit a multi-output ridge regression to the training nDCG@10 curve after removing each row mean. Use standardized features grouped into query length, mean term IDF, lexical character cues (digits and uppercase tokens), top-ten overlap, and normalized score gaps. Fix the ridge penalty to 0.1 times the training size. Select the largest predicted utility, resolving ties toward the lower lexical weight. Drop one group and refit for each ablation.
- Report nDCG@10 with linear gains, Recall@10, MRR@10, raw per-query paired deltas, 10,000 paired bootstrap replicates, and a weight reassignment control. The oracle uses test labels for diagnostics only. Include a cross-collection policy transfer check with the source scaler frozen.
- Measure warm, one-query latency with resident indexes including encoding and ranking. Keep setup cost separate. Document hardware and the timing sample. Run metric and selection checks before model comparisons.
- Account for unsuccessful results, ties, and held-out performance losses. Preserve the experiment outputs and script used for the paper.

## ARIS workflow

Planning and literature checks informed this protocol. Implementation and sanity checks precede full evaluation. The analysis, paper, and code are checked against saved outputs. This file records the design and is not an external preregistration.
