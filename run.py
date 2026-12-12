"""Train on the official training split, evaluate once on the held-out queries."""
import argparse
import csv
import json
import os
import platform
from pathlib import Path
from time import perf_counter_ns
from importlib.metadata import version

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
import torch
from prepare import CHECKSUM, REVISION, Encoder, dataset
from retrieval import BM25, GRID, GROUPS, Policy, checks, evaluate, features, order, qrels, rrf, scale


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def normalized(text):
    return " ".join(text.lower().split())


class Collection:
    def __init__(self, cache, name):
        self.name = name
        self.documents, self.queries = dataset(name, cache)
        self.did = list(self.documents)
        self.qid = list(self.queries)
        start = perf_counter_ns()
        self.index = BM25(self.documents.values())
        self.index_ms = (perf_counter_ns() - start) / 1e6
        with np.load(cache / (name + ".npz")) as data:
            assert self.did == data["did"].tolist() and self.qid == data["qid"].tolist()
            assert str(data["revision"]) == REVISION
            self.documents_dense = data["documents"]
            self.scores = data["queries"] @ self.documents_dense.T
        self.train = qrels(cache, name, self.did, "train")
        self.test = qrels(cache, name, self.did, "test")
        assert not self.train.keys() & self.test.keys()
        heldout = {normalized(self.queries[q]) for q in self.test}
        self.excluded = [q for q in self.train if normalized(self.queries[q]) in heldout]
        for q in self.excluded:
            del self.train[q]
        self.x, self.train_scores, _, _ = self.score_split(self.train, False)
        y = self.train_scores[:, :, 0]
        self.fixed = int(np.round(y.mean(0), 12).argmax())
        self.policy = Policy(self.x, y)
        self.reduced = {g: Policy(self.x, y, exclude=g) for g in GROUPS}

    def score_split(self, labels, save):
        x, grid, reciprocal, rankings = [], [], [], []
        row_ids = {k: i for i, k in enumerate(self.qid)}
        for q in sorted(labels):
            text = self.queries[q]
            lexical = scale(self.index.score(text))
            neural = scale(self.scores[row_ids[q]].astype(float))
            x.append(features(text, self.index, lexical, neural))
            top = [order(a * lexical + (1-a) * neural)[:10] for a in GRID]
            grid.append([evaluate(t, labels[q]) for t in top])
            if save:
                fused = order(rrf(lexical, neural))[:10]
                reciprocal.append(evaluate(fused, labels[q]))
                rankings.append(top + [fused])
        return np.array(x), np.array(grid), np.array(reciprocal), rankings


def report(ds, source, results):
    x, grid, reciprocal, rankings = ds.score_split(ds.test, True)
    n = len(x)
    rows = np.arange(n)
    selected = ds.policy.select(x)
    choices = {"BM25": np.full(n, 10), "MiniLM": np.zeros(n, dtype=int),
               "Equal": np.full(n, 5), "Fixed": np.full(n, ds.fixed),
               "Adaptive": selected, "Transfer": source.policy.select(x)}
    for group, policy in ds.reduced.items():
        choices["No_" + group] = policy.select(x)
    metrics = {k: grid[rows, idx] for k, idx in choices.items()}
    metrics["RRF"] = reciprocal
    oracle = grid[:, :, 0].argmax(1)
    summary = [{"method": k, "ndcg10": m[:, 0].mean(), "recall10": m[:, 1].mean(),
                "mrr10": m[:, 2].mean()} for k, m in metrics.items()]
    write_rows(results / "summary.csv", summary)
    write_rows(results / "grid.csv", [
        {"alpha": a, "train_ndcg": ds.train_scores[:, j, 0].mean(),
         "test_ndcg": grid[:, j, 0].mean(), "adaptive_count": int((selected == j).sum())}
        for j, a in enumerate(GRID)])
    query_rows, top_rows = [], []
    for i, q in enumerate(sorted(ds.test)):
        item = {"qid": q, "alpha": GRID[selected[i]], "transfer_alpha": GRID[choices["Transfer"][i]],
                "overlap": x[i, 4], "oracle_ndcg": grid[i, oracle[i], 0]}
        for k, m in metrics.items():
            if k.startswith("No_"):
                item[k + "_alpha"] = GRID[choices[k][i]]
            for j, metric in enumerate(("ndcg", "recall", "mrr")):
                item[k + "_" + metric] = m[i, j]
        item["adaptive_minus_fixed"] = metrics["Adaptive"][i, 0] - metrics["Fixed"][i, 0]
        query_rows.append(item)
        for j, top in enumerate(rankings[i]):
            top_rows.append({"qid": q, "ranking": f"{GRID[j]:.1f}" if j < len(GRID) else "RRF",
                             "document_ids": " ".join(ds.did[d] for d in top)})
    write_rows(results / "queries.csv", query_rows)
    write_rows(results / "rankings.csv", top_rows)
    rng = np.random.default_rng(2026)
    ids = rng.integers(0, n, (10000, n))
    # Expected performance under every reassignment of the observed weights.
    unpaired = grid[:, :, 0] @ (np.bincount(selected, minlength=len(GRID)) / n)
    gaps = {}
    for k in ["Fixed", "RRF", "Equal", "MiniLM", "BM25", "Transfer"]:
        delta = metrics["Adaptive"][:, 0] - metrics[k][:, 0]
        ci = np.quantile(delta[ids].mean(1), [0.025, 0.975])
        gaps[k] = {"mean": float(delta.mean()), "interval": ci.tolist(),
                   "win": int((delta > 1e-12).sum()), "tie": int((abs(delta) <= 1e-12).sum()),
                   "loss": int((delta < -1e-12).sum())}
    null = np.array([grid[rows, rng.permutation(selected), 0].mean() for _ in range(10000)])
    observed = float(metrics["Adaptive"][:, 0].mean())
    stats = dict(documents=len(ds.did), train=len(ds.train), test=n, excluded=sorted(ds.excluded),
                 test_judgments=sum(map(len, ds.test.values())), fixed=float(GRID[ds.fixed]),
                 mean_weight=float(GRID[selected].mean()), oracle=float(grid[rows, oracle, 0].mean()),
                 reassigned=float(unpaired.mean()), assignment_gain=observed - float(unpaired.mean()),
                 shuffle_interval=np.quantile(null, [.025, .975]).tolist(),
                 shuffle_p=float((1 + (null >= observed - 1e-12).sum()) / 10001), paired=gaps)
    (results / "diagnostics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(ds.name, stats["train"], stats["test"], "fixed", stats["fixed"], gaps["Fixed"], flush=True)


def measure(ds, encoder, results):
    """Time each method independently, with precomputed document vectors."""
    def run(k, text):
        if k != "MiniLM":
            lexical = scale(ds.index.score(text))
        if k != "BM25":
            vec = encoder.encode([text])[0]
            neural = scale((ds.documents_dense @ vec).astype(float))
        if k == "MiniLM":
            scores = neural
        elif k == "BM25":
            scores = lexical
        elif k == "RRF":
            scores = rrf(lexical, neural)
        else:
            alpha = GRID[ds.fixed] if k == "Fixed" else 0.5
            if k == "Adaptive":
                x = features(text, ds.index, lexical, neural)
                alpha = GRID[ds.policy.select([x])[0]]
            scores = alpha * lexical + (1-alpha) * neural
        return order(scores)[:10]

    rng = np.random.default_rng(19)
    sample = rng.choice(sorted(ds.test), 110, replace=False)
    methods = ["BM25", "MiniLM", "Equal", "Fixed", "RRF", "Adaptive"]
    times = []
    for i, q in enumerate(sample):
        for k in rng.permutation(methods):
            start = perf_counter_ns()
            run(k, ds.queries[q])
            duration = (perf_counter_ns() - start) / 1e6
            if i >= 10:
                times.append({"qid": q, "method": k, "ms": duration})
    write_rows(results / "timings.csv", times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    checks()
    torch.set_num_threads(4)
    datasets = [Collection(args.cache, name) for name in CHECKSUM]
    encoder = Encoder("cpu")
    for i, ds in enumerate(datasets):
        target = args.output / ds.name
        target.mkdir(parents=True, exist_ok=True)
        report(ds, datasets[1-i], target)
        measure(ds, encoder, target)
    processor = platform.processor()
    if platform.system() == "Windows":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            processor = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    info = {"platform": platform.system(), "python": platform.python_version(), "cpu": processor,
            "bm25_index_ms": {ds.name: ds.index_ms for ds in datasets},
            "model_revision": REVISION, "timing_device": "cpu", "torch_threads": 4,
            "packages": {k:version(k) for k in ("torch","numpy","transformers","requests","matplotlib")}}
    (args.output / "environment.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
