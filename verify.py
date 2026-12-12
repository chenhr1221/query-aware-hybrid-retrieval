"""Re-score all stored rankings from the original qrels without importing the retriever."""
import argparse
import csv
import hashlib
import json
import math
import statistics
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

HASHES = {"scifact": "5f7d1de60b170fc8027bb7898e2efca1",
          "nfcorpus": "a89dba18a62ef92f7d323ec890a0d38d"}


def records(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def match(a, b):
    assert abs(float(a) - float(b)) < 1e-10, (a, b)


def score(top, gold):
    grades = [gold.get(doc, 0) for doc in top]
    def dcg(values):
        return sum(g / math.log2(i + 2) for i, g in enumerate(values[:10]))
    return (dcg(grades) / dcg(sorted(gold.values(), reverse=True)),
            sum(g > 0 for g in grades) / len(gold),
            next((1 / i for i, g in enumerate(grades, 1) if g), 0))


def verify(cache, results, name):
    archive = cache / (name + ".zip")
    if not archive.exists():
        cache.mkdir(parents=True, exist_ok=True)
        url = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/"
        with urllib.request.urlopen(url + archive.name, timeout=120) as response:
            data = response.read()
        assert hashlib.md5(data).hexdigest() == HASHES[name]
        archive.write_bytes(data)
    assert hashlib.md5(archive.read_bytes()).hexdigest() == HASHES[name]
    gold = defaultdict(dict)
    with zipfile.ZipFile(archive) as z:
        docs = {json.loads(line)["_id"] for line in z.open(name + "/corpus.jsonl")}
        for row in z.read(name + "/qrels/test.tsv").decode().splitlines()[1:]:
            q, d, g = row.split()
            if int(g) > 0:
                gold[q][d] = int(g)
    root = results / name
    stats = json.loads((root / "diagnostics.json").read_text())
    assert len(gold) == stats["test"] and len(docs) == stats["documents"]
    assert sum(map(len, gold.values())) == stats["test_judgments"]
    scores, positives = {}, {}
    for row in records(root / "rankings.csv"):
        q, label = row["qid"], row["ranking"]
        ids = row["document_ids"].split()
        assert q in gold and len(ids) == len(set(ids)) == 10 and set(ids) <= docs
        assert (q, label) not in scores
        scores[q, label] = score(ids, gold[q])
        positives[q, label] = set(ids) & gold[q].keys()
    assert len(scores) == 12 * len(gold)
    grid = records(root / "grid.csv")
    assert len(grid) == 11
    fixed = float(max(grid, key=lambda r: float(r["train_ndcg"]))["alpha"])
    match(fixed, stats["fixed"])
    rows = records(root / "queries.csv")
    assert len(rows) == len(gold) and {r["qid"] for r in rows} == set(gold)
    freq = Counter(float(r["alpha"]) for r in rows)
    for j, r in enumerate(grid):
        a = float(r["alpha"])
        match(a, j / 10)
        assert int(r["adaptive_count"]) == freq[a]
        match(sum(scores[q, f"{a:.1f}"][0] for q in gold) / len(rows), r["test_ndcg"])
    match(sum(float(r["test_ndcg"]) * int(r["adaptive_count"]) for r in grid)
          / len(rows), stats["reassigned"])
    metrics = ("ndcg", "recall", "mrr")
    summary = records(root / "summary.csv")
    for r in rows:
        q = r["qid"]
        keys = {"Fixed": fixed, "Adaptive": float(r["alpha"]), "BM25": 1,
                "MiniLM": 0, "Equal": .5, "Transfer": float(r["transfer_alpha"])}
        keys.update({k[:-6]: float(v) for k, v in r.items() if k.startswith("No_") and k.endswith("_alpha")})
        available = [scores[q, f"{a/10:.1f}"] for a in range(11)]
        match(max(s[0] for s in available), r["oracle_ndcg"])
        for s in summary:
            method = s["method"]
            triplet = tuple(float(r[method + "_" + k]) for k in metrics)
            label = "RRF" if method == "RRF" else f"{keys[method]:.1f}"
            for a, b in zip(triplet, scores[q, label]):
                match(a, b)
        match(float(r["Adaptive_ndcg"])-float(r["Fixed_ndcg"]), r["adaptive_minus_fixed"])
    match(sum(float(r["oracle_ndcg"]) for r in rows) / len(rows), stats["oracle"])
    for s in summary:
        for k in metrics:
            match(sum(float(r[s["method"] + "_" + k]) for r in rows) / len(rows), s[k+"10"])
    print(name, len(scores), "rankings and", len(summary)*3, "summary metrics verified")
    if (root / "robustness.json").exists():
        extras(root, rows, scores, positives, fixed, stats)
    else:
        print("Supplement absent. Run robustness.py to generate the exploratory controls.")
    if (root / "rrf_positive.json").exists():
        extra = records(root/"rrf_positive.csv")
        aggregate = json.loads((root/"rrf_positive.json").read_text())
        assert len(extra) == len(rows)
        for r, base in zip(extra, rows):
            assert r["qid"] == base["qid"]
            ids = r["document_ids"].split()
            assert len(ids) == len(set(ids)) == 10 and set(ids) <= docs
            for k, v in zip(metrics, score(ids,gold[r["qid"]])):
                match(r[k], v)
            match(float(base["Adaptive_ndcg"])-float(r["ndcg"]),r["adaptive_minus_positive_rrf"])
        for k in metrics:
            match(statistics.mean(float(r[k]) for r in extra),aggregate[k])
        match(statistics.mean(float(r["adaptive_minus_positive_rrf"]) for r in extra),aggregate["difference"])
        print(len(extra), "positive-only RRF rankings verified")


def extras(root, rows, scores, positives, fixed, stats):
    report = json.loads((root / "robustness.json").read_text())
    controls = records(root / "controls.csv")
    assert len(rows) == len(controls)
    changed = Counter()
    effects = defaultdict(list)
    opportunity = Counter()
    for r, c in zip(rows, controls):
        q = r["qid"]
        assert q == c["qid"]
        for k in report["ndcg"]:
            a = float(c[k + "_alpha"])
            match(a * 10, round(a * 10))
            match(scores[q, f"{a:.1f}"][0], c[k + "_ndcg"])
        match(c["filtered_fixed_alpha"], report["filtered_fixed_weight"])
        delta = float(r["adaptive_minus_fixed"])
        can_improve = float(r["oracle_ndcg"]) - float(r["Fixed_ndcg"]) > 1e-12
        assert int(c["opportunity"]) == int(can_improve)
        opportunity[can_improve] += 1
        effects[can_improve].append(delta)
        if abs(delta) > 1e-12:
            same = positives[q, f"{fixed:.1f}"] == positives[q, f"{float(r['alpha']):.1f}"]
            changed["same" if same else "different"] += 1
    for k, v in report["ndcg"].items():
        match(statistics.mean(float(r[k+"_ndcg"]) for r in controls), v)
    match(report["ndcg"]["filtered_adaptive"]-report["ndcg"]["filtered_fixed"],report["filtered_delta"])
    assert opportunity[True] == report["opportunities"]
    assert sum(x < -1e-12 for x in effects[False]) == report["losses_without_opportunity"]
    for flag, val in zip([True, False], report["contributions"]):
        match(sum(effects[flag]) / len(rows), val)
    match(sum(report["contributions"]),stats["paired"]["Fixed"]["mean"])
    draws = records(root / "refits.csv")
    assert len(draws) == report["repetitions"] == 10000
    counts = Counter(round(10*float(t["fixed_alpha"])) for t in draws)
    assert [counts[j] for j in range(11)] == report["fixed_counts"]
    pct = statistics.quantiles([float(t["adaptive_minus_fixed"]) for t in draws],
                               n=1000, method="inclusive")
    for j, num in zip([24, 499, 974], report["refit_percentiles"]):
        match(pct[j], num)
    print("Supplement verified. nDCG changes by judged-positive set:", dict(changed))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions.")
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--output", type=Path, default=Path("results"))
    args = p.parse_args()
    for dataset in HASHES:
        verify(args.cache, args.output, dataset)
