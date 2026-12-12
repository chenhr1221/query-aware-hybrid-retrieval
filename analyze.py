"""Post-hoc sensitivity analysis, latency aggregation and the paper figure."""
import argparse
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from verify import records


def sensitivity(name, cache, root):
    with zipfile.ZipFile(cache / (name + ".zip")) as z:
        text = {r["_id"]: r["text"] for r in map(json.loads, z.open(name+"/queries.jsonl"))}
        def judgments(split):
            out = defaultdict(dict)
            for row in z.read(f"{name}/qrels/{split}.tsv").decode().splitlines()[1:]:
                q, d, grade = row.split()
                if int(grade) > 0:
                    out[q][d] = int(grade)
            return out
        train, test = judgments("train"), judgments("test")
    info = json.loads((root / "diagnostics.json").read_text())
    for q in info["excluded"]:
        del train[q]
    norm = {k: " ".join(v.lower().split()) for k, v in text.items()}
    assert not {norm[k] for k in test} & {norm[k] for k in train}
    tokens = {k: set(re.findall(r"[^\W_]+", v)) for k, v in norm.items()}
    rows = records(root / "queries.csv")
    delta = np.array([float(r["adaptive_minus_fixed"]) for r in rows])
    seen = {d for judgments in train.values() for d in judgments}
    disjoint = np.array([not seen.intersection(test[r["qid"]]) for r in rows])
    subset = delta[disjoint]
    interval = None
    if len(subset):
        samples = np.random.default_rng(2026).integers(0, len(subset), (10000,len(subset)))
        interval = np.percentile(subset[samples].mean(1),[2.5,97.5]).tolist()
    similar, shared, clusters = [], 0, defaultdict(list)
    for i, row in enumerate(rows):
        q = row["qid"]
        s = tokens[q]
        near = [t for t in train if len(s & tokens[t]) >= .8 * max(1, len(s | tokens[t]))]
        similar.append(bool(near))
        shared += int(any(test[q].keys() & train[t].keys() for t in near))
        clusters[tuple(sorted(test[q].items()))].append(delta[i])
    sums = np.array([sum(x) for x in clusters.values()])
    sizes = np.array([len(x) for x in clusters.values()])
    draw = np.random.default_rng(27).integers(0, len(sums), (10000, len(sums)))
    ci = np.quantile(sums[draw].sum(1)/sizes[draw].sum(1), [.025, .975])
    timing = defaultdict(list)
    for r in records(root / "timings.csv"):
        timing[r["method"]].append(float(r["ms"]))
    assert all(len(x) == 100 for x in timing.values())
    moments = {k: np.percentile(v, [50, 95]).tolist() for k, v in sorted(timing.items())}
    out = dict(no_shared_positive=len(subset), no_shared_interval=interval,
               no_shared_delta=float(subset.mean()) if len(subset) else None,
               similar_count=sum(similar), similar_sharing_document=shared,
               dissimilar_count=len(similar)-sum(similar),
               delta_excluding_similar=float(delta[~np.array(similar)].mean()),
               identical_judgment_clusters=len(clusters), cluster_interval=ci.tolist(),
               changed_weight=sum(abs(float(r["alpha"])-info["fixed"]) > 1e-9 for r in rows),
               oracle_can_improve=sum(float(r["oracle_ndcg"]) > float(r["Fixed_ndcg"])+1e-12 for r in rows),
               latency_ms_median_p95=moments)
    print(name, out)
    (root / "sensitivity.json").write_text(json.dumps(out, indent=2), encoding="utf8")


def figure(output, target):
    plt.rcParams.update({"font.size": 8.5, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#84929c",
                         "axes.labelcolor": "#203242", "xtick.color": "#34495e",
                         "ytick.color": "#34495e", "axes.titleweight": "bold"})
    fig, ax = plt.subplots(2, 2, figsize=(6.8, 3.12), sharex=True, height_ratios=[1.65, 1])
    for j, name in enumerate(["SciFact", "NFCorpus"]):
        root = output / name.lower()
        data = records(root / "grid.csv")
        info = json.loads((root / "diagnostics.json").read_text())
        a = np.array([float(r["alpha"]) for r in data])
        n = np.array([int(r["adaptive_count"]) for r in data])
        top, bottom = ax[:, j]
        for panel in (top, bottom):
            panel.grid(axis="y", color="#dce3e8", linewidth=.55)
            panel.set_axisbelow(True)
            panel.tick_params(length=2, pad=3)
            panel.axvline(info["fixed"], color="#8193a1", zorder=0, ls=":", lw=1.25)
        top.set_title(name, loc="left", fontsize=10, pad=5)
        top.plot(a, [float(r["train_ndcg"]) for r in data], "s--", markersize=3,
                 color="#b3591c", lw=1.1, label="Train")
        top.plot(a, [float(r["test_ndcg"]) for r in data], "o-", markersize=3.5,
                 color="#155a86", lw=1.45, label="Test")
        top.legend(ncol=2, loc="lower center", frameon=False, fontsize=8, columnspacing=1)
        top.margins(y=.12)
        bottom.bar(a, 100*n/n.sum(), width=.067, color="#12776f")
        bottom.set(xticks=np.linspace(0, 1, 6), xlim=(-.06, 1.06), ylim=(0, 42), yticks=[0,20,40],
                   xlabel="BM25 weight")
    ax[0, 0].set_ylabel("nDCG@10")
    ax[1, 0].set_ylabel("Chosen (%)")
    fig.subplots_adjust(left=.102, right=.994, top=.91, bottom=.145, wspace=.23, hspace=.18)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--output", type=Path, default=Path("results"))
    p.add_argument("--figure", type=Path, default=Path("paper/weights.pdf"))
    args = p.parse_args()
    for collection in ["scifact", "nfcorpus"]:
        sensitivity(collection, args.cache, args.output / collection)
    figure(args.output, args.figure)
